# tests/test_messages_without_a_network.py
"""The messages of a call that trains no network.

The KSG and the Gaussian estimator read the rows directly. A call with one of them builds no encoder and trains no
network, so its messages describe neither. The data check warns about a property of a signal where the property changes
the estimate of the estimator of the call.
"""
import logging
import re
import warnings

import numpy as np
import pytest

import neural_mi as nmi

GAUSSIAN = nmi.Estimator('gaussian')
KSG = nmi.Estimator('ksg')
PLAIN_KSG = nmi.Estimator('ksg', gaussianize=False)
NETWORK = dict(model=nmi.Model(embedding_dim=2, hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=1))
UNSCALED = {**NETWORK, 'model': nmi.Model(embedding_dim=2, hidden_dim=8, n_layers=1, use_input_scaling=False)}
QUIET = dict(show_progress=False, seed=0)

_rng = np.random.default_rng(0)
Z = _rng.normal(size=(600, 1))
X = Z + 0.5 * _rng.normal(size=(600, 2))
Y = Z + 0.5 * _rng.normal(size=(600, 1))
TRAINS = [np.sort(_rng.uniform(0, 100, 900)) for _ in range(2)]
OTHER = [np.sort(_rng.uniform(0, 100, 700))]
SIGNALS = {
    'as it is': X,
    'loud': 1000 * X,
    'two scales': X * [1.0, 1e4],
    'far from zero': X + 1e7,
    'mostly one value': np.where(_rng.random(X.shape) < 0.92, 0.0, X),
    'heavy tails': np.sign(X) * np.abs(X) ** 5,
}
CALLS = {
    'rows': lambda x, **k: nmi.mi(x, Y, **k),
    'windows': lambda x, **k: nmi.mi(x, Y, window_size=5, **k),
    'over time': lambda x, **k: nmi.transfer_entropy(source=x, target=Y, history_window=2, **k),
    'the correction': lambda x, **k: nmi.mi(x, Y, rigorous=True, **k),
}
# The words that may name a network. The first four say that the call trains none. On tied values KSG names the
# estimators that train a network as the ones to use.
MAY_NAME_A_NETWORK = ('This call trains no network, because its estimator reads the rows directly.',
                      "With Estimator('ksg') no network is trained.", 'estimates without a network',
                      'an estimate without a network holds none out', 'Use the trained estimators on spike windows')


def _said(call):
    """The result of ``call()``, the texts of its warnings and the lines of its log."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = call()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return result, [' '.join(str(w.message).split()) for w in caught], lines


def _with(texts, part):
    return [text for text in texts if part in text and 'was raised' not in text]


# ---------------------------------------------------------------------------
# The data check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('estimator', [KSG, PLAIN_KSG, GAUSSIAN], ids=['ksg', 'plain ksg', 'gaussian'])
@pytest.mark.parametrize('call', CALLS)
@pytest.mark.parametrize('signal', SIGNALS)
def test_no_message_describes_an_encoder_or_a_network(signal, call, estimator):
    _, warned, lines = _said(lambda: CALLS[call](SIGNALS[signal], estimator=estimator, **QUIET))
    for text in warned + lines:
        for words in MAY_NAME_A_NETWORK:
            text = text.replace(words, '')
        assert not re.search(r'encoder|network|epoch|\btrain', text), text


@pytest.mark.parametrize('signal, part', [('loud', 'have a typical scale of'),
                                          ('far from zero', 'have a typical mean of')])
def test_a_scale_far_from_one_warns_where_a_network_starts(signal, part):
    """A network starts from weights sized for inputs of unit scale. The two other estimators give the estimate of the
    signal at unit scale."""
    _, warned, _ = _said(lambda: nmi.mi(SIGNALS[signal], Y, **UNSCALED, **QUIET))
    assert len(_with(warned, part)) == 1
    for estimator in (KSG, GAUSSIAN):
        _, warned, _ = _said(lambda: nmi.mi(SIGNALS[signal], Y, estimator=estimator, **QUIET))
        assert not _with(warned, part)
    for estimator in (KSG, GAUSSIAN):
        assert nmi.mi(1000 * X, Y, estimator=estimator, **QUIET).estimate == pytest.approx(
            nmi.mi(X, Y, estimator=estimator, **QUIET).estimate, abs=1e-6)


def test_scales_that_spread_warn_where_the_estimator_scales_each_channel():
    part = 'The standard deviations of the channels of the signal `x` span a factor of'
    _, warned, _ = _said(lambda: nmi.mi(SIGNALS['two scales'], Y, estimator=KSG, **QUIET))
    [text] = _with(warned, part)
    assert "nmi.Estimator('ksg') scales each channel to unit scale and so gives every channel the same weight." in text
    assert text.endswith('so the estimate can come out lower. Leave such a channel out of the call.')
    # The value of the Gaussian estimator does not depend on the scale of a channel.
    result, warned, _ = _said(lambda: nmi.mi(SIGNALS['two scales'], Y, estimator=GAUSSIAN, **QUIET))
    assert not _with(warned, part)
    assert result.estimate == pytest.approx(nmi.mi(X, Y, estimator=GAUSSIAN, **QUIET).estimate, abs=1e-6)


def test_quiet_channels_of_noise_lower_the_estimate_of_ksg_alone():
    """The reason that the warning of KSG gives. The Gaussian estimator needs none."""
    noise = 1e-3 * np.random.default_rng(1).normal(size=(600, 6))
    change = {name: nmi.mi(np.c_[X, noise], Y, estimator=estimator, **QUIET).estimate
              - nmi.mi(X, Y, estimator=estimator, **QUIET).estimate
              for name, estimator in (('ksg', KSG), ('gaussian', GAUSSIAN))}
    assert change['ksg'] < -0.1 and change['gaussian'] > 0


def test_an_offset_warns_for_every_estimator():
    """The call builds its rows in single precision, whatever reads them."""
    for settings in (dict(estimator=KSG), dict(estimator=GAUSSIAN), NETWORK):
        _, warned, _ = _said(lambda: nmi.mi(SIGNALS['far from zero'], Y, **settings, **QUIET))
        [text] = _with(warned, 'Preprocessing(warn_offset_above=100000)')
        assert 'The call builds its rows in single precision.' in text
        assert 'so no scaling of the rows can recover what is lost.' in text


@pytest.mark.parametrize('settings, reason', [
    (dict(estimator=KSG), None),
    (dict(estimator=PLAIN_KSG), 'Scaling divides by the standard deviation.'),
    (dict(estimator=GAUSSIAN), "nmi.Estimator('gaussian') reads the covariance of the rows. The extreme values set it, "
                               "so the estimate can miss the dependence of all other values."),
    (NETWORK, 'Scaling divides by the standard deviation.')], ids=['ksg', 'plain ksg', 'gaussian', 'network'])
def test_heavy_tails_warn_where_they_change_the_estimate(settings, reason):
    result, warned, _ = _said(lambda: nmi.mi(SIGNALS['heavy tails'], Y, **settings, **QUIET))
    texts = _with(warned, 'heavy tails')
    if reason is None:
        # KSG maps each column through its ranks by default, so the extreme values of a channel do not set its scale.
        assert not texts
        assert result.estimate == pytest.approx(nmi.mi(X, Y, **settings, **QUIET).estimate, abs=0.02)
    else:
        assert len(texts) == 1 and reason in texts[0] and "Preprocessing(channel_transform='copula')" in texts[0]


def test_one_repeated_value_warns_where_an_encoder_scales_the_channel():
    part = 'of the values are one repeated value'
    assert len(_with(_said(lambda: nmi.mi(SIGNALS['mostly one value'], Y, **NETWORK, **QUIET))[1], part)) == 1
    for estimator in (KSG, GAUSSIAN):
        assert not _with(_said(lambda: nmi.mi(SIGNALS['mostly one value'], Y, estimator=estimator, **QUIET))[1], part)


def test_a_grid_with_a_network_has_the_messages_of_the_network():
    for grid in (['gaussian', 'infonce'], ['infonce', 'ksg']):
        _, warned, lines = _said(lambda: nmi.mi(SIGNALS['two scales'], Y, sweep_grid={'estimator': grid}, **NETWORK,
                                                **QUIET))
        assert 'Its encoder scales each channel to unit scale' in _with(warned, 'span a factor of')[0]
        assert 'by its encoder' in _with(lines, 'Data check for mi()')[0]


@pytest.mark.parametrize('grid, warns', [(['gaussian', 'ksg'], True), (['ksg'], True), (['gaussian'], False)])
def test_a_grid_of_estimators_without_a_network_warns_for_the_one_that_reads_the_property(grid, warns):
    _, warned, _ = _said(lambda: nmi.mi(SIGNALS['two scales'], Y, estimator=GAUSSIAN, sweep_grid={'estimator': grid},
                                        **QUIET))
    texts = _with(warned, 'span a factor of')
    assert bool(texts) == warns and all("nmi.Estimator('ksg') scales each channel" in text for text in texts)


def test_a_grid_over_gaussianize_warns_about_heavy_tails():
    _, warned, _ = _said(lambda: nmi.mi(SIGNALS['heavy tails'], Y, estimator=KSG,
                                        sweep_grid={'gaussianize': [True, False]}, **QUIET))
    assert len(_with(warned, 'heavy tails')) == 1


@pytest.mark.parametrize('settings, says', [(dict(estimator=KSG), False), (dict(estimator=GAUSSIAN), False),
                                            (NETWORK, True)], ids=['ksg', 'gaussian', 'network'])
def test_the_warning_about_a_spike_signal_names_the_scaling_of_a_network_only(settings, says):
    spikes = nmi.Spikes(TRAINS, bin_size=0.1), nmi.Spikes(OTHER, bin_size=0.1)
    standard = nmi.Preprocessing(channel_transform='std')
    _, warned, _ = _said(lambda: nmi.mi(*spikes, window_size=0.5, preprocessing=standard, **settings, **QUIET))
    texts = _with(warned, 'signal, as it is. The settings of its record')
    assert len(texts) == 2
    end = ('divides the rows of a spike signal by one number for the whole signal inside the network.' if says
           else 'set the values of its rows.')
    assert all(text.endswith(end) for text in texts)


# ---------------------------------------------------------------------------
# The covariance of padded spike times
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('settings, warns', [
    (dict(estimator=GAUSSIAN), True),
    (dict(sweep_grid={'estimator': ['ksg', 'gaussian']}), True),
    (dict(sweep_grid={'estimator': ['gaussian', 'infonce']}, **NETWORK), True),
    (dict(estimator=GAUSSIAN, sweep_grid={'estimator': ['ksg']}), False),
    (dict(estimator=KSG), False)],
    ids=['the estimator', 'a grid', 'a grid with a network', 'a grid without it', 'ksg'])
def test_the_warning_about_padded_spike_times_reads_every_configuration(settings, warns):
    _, warned, _ = _said(lambda: nmi.mi(nmi.Spikes(TRAINS), nmi.Spikes(OTHER), window_size=0.5, **settings, **QUIET))
    texts = _with(warned, "nmi.Estimator('gaussian') reads the covariance of the rows. The rows of `x` and `y` hold "
                          "spike times padded to a common length")
    assert len(texts) == int(warns)


# ---------------------------------------------------------------------------
# The gamma ladder
# ---------------------------------------------------------------------------

def _ladder(**settings):
    lines = _said(lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **settings, **QUIET))[2]
    [line] = [found.group(1) for found in (re.search(r'the gamma ladder (.*)\.$', text) for text in lines) if found]
    return line


def test_the_line_about_the_ladder_counts_the_networks_and_the_other_estimates():
    """The three rungs have 1, 2 and 3 chunks, so each configuration has 6 estimates."""
    assert _ladder(estimator=KSG) == _ladder(estimator=GAUSSIAN) == 'makes 6 estimates without a network'
    assert _ladder(**NETWORK) == 'trains 6 networks'
    assert _ladder(sweep_grid={'estimator': ['infonce', 'gaussian', 'ksg']}, **NETWORK) == (
        'trains 6 networks and makes 12 estimates without a network')


# ---------------------------------------------------------------------------
# Training(use_random_window_offset=...)
# ---------------------------------------------------------------------------

class TestTheOffsetOfTheRows:
    """The plan of a call whose rows can move keeps a step at the end of its grid for the offset, so the setting decides
    how many rows every estimator reads. The rows can move where a window of the call cuts them and where a stride above
    one thins the rows of a quantity over time."""

    IGNORED = 'These settings have no effect in this call and are ignored: Training(use_random_window_offset=...)'

    @staticmethod
    def _te(value, stride, estimator=GAUSSIAN, **settings):
        return _said(lambda: nmi.transfer_entropy(
            source=X[:400], target=Y[:400], history_window=2, stride=stride, estimator=estimator,
            training=nmi.Training(use_random_window_offset=value), **settings, **QUIET))

    @staticmethod
    def _rows(lines):
        return int(re.search(r'Data check: (\d+) rows reach the estimator', ' '.join(lines)).group(1))

    @pytest.mark.parametrize('estimator', [KSG, GAUSSIAN], ids=['ksg', 'gaussian'])
    def test_a_stride_reads_the_setting(self, estimator):
        rows = {}
        for value in (True, False):
            _, warned, lines = self._te(value, 3, estimator)
            assert not _with(warned, 'use_random_window_offset')
            rows[value] = self._rows(lines)
        assert rows == {True: 132, False: 133}

    @pytest.mark.parametrize('value', [True, False])
    def test_rows_that_cannot_move_give_one_warning(self, value):
        for warned in (self._te(value, 1)[1], _said(lambda: nmi.mi(
                X, Y, estimator=GAUSSIAN, training=nmi.Training(use_random_window_offset=value), **QUIET))[1]):
            [text] = _with(warned, 'use_random_window_offset')
            assert text.startswith(self.IGNORED)

    def test_a_grid_over_the_setting_runs_where_a_stride_reads_it(self):
        grid = {'use_random_window_offset': [True, False]}
        result = nmi.transfer_entropy(source=X[:400], target=Y[:400], history_window=2, stride=3, estimator=GAUSSIAN,
                                      sweep_grid=grid, **QUIET)
        table = result.dataframe.set_index('use_random_window_offset')['estimate_mean']
        for value in (True, False):
            assert table[value] == pytest.approx(self._te(value, 3)[0].estimate, abs=1e-12)
        assert table[True] != table[False]
        with pytest.raises(ValueError, match="varies 'use_random_window_offset', but nothing in this call reads"):
            nmi.transfer_entropy(source=X[:400], target=Y[:400], history_window=2, stride=1, estimator=GAUSSIAN,
                                 sweep_grid=grid, **QUIET)
