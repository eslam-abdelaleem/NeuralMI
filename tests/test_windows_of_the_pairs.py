# tests/test_windows_of_the_pairs.py
"""The windows that the pairs of channels of a call read (``pairwise``). The windows of every pair start at the times of
the windows of the call. A pair keeps the windows in which each of its spike trains has a spike. In everything else a
pair is the call of its two channels. The rule is the same whether the windows move at each epoch or stay
(``Training(use_random_window_offset=...)``)."""
import logging
import pickle
import re
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis.pairwise import PairsOfAPlan
from neural_mi.data.plan import ChosenTimes, RowPlan, Stream, resolve_stream

BOTH = pytest.mark.parametrize('moves', [True, False], ids=['windows that move', 'windows that stay'])
GAUSSIAN, KSG = nmi.Estimator('gaussian'), nmi.Estimator('ksg')
WINDOW, BINS = 0.4, 2
IN_BINS = dict(bin_size=WINDOW / BINS)


def _trains(rates, seed, start=0.0, length=120.0):
    """Spike trains of ``rates`` spikes per second."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(start, start + length, rng.poisson(rate * length))) for rate in rates]


def _followed(train, leader, seed):
    """``train`` with 60% of the spikes of ``leader`` 3 ms later, so that the two trains share information."""
    follows = np.random.default_rng(seed).random(len(leader)) < 0.6
    return np.sort(np.concatenate([train, leader[follows] + 0.003]))


def _on_one_clock(trains, first=0.0, last=120.0):
    """The trains with a spike of each at ``first`` and at ``last``. Any two of them then start and end together."""
    return [np.concatenate([[first], train[(train > first) & (train < last)], [last]]) for train in trains]


# A recording of three neurons, of which the second follows the first. The first neuron of another recording follows it
# too. The third recording is the signal `given`.
X = _trains((1.0, 1.5, 3.0), 0)
X[1] = _followed(X[1], X[0], 1)
Y = _trains((2.0, 1.0), 2, start=1.3)
Y[0] = _followed(Y[0], X[0], 3)
GIVEN = _trains((3.0, 1.0), 4)


def _said(call):
    """The result of a call, or the error that stops it, with the warnings and the lines of the log."""
    lines, handler = [], logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    logger = logging.getLogger('neural_mi')
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = call()
            except (nmi.InsufficientDataError, ValueError) as error:
                result = error
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return result, [str(warning.message) for warning in caught], lines


def _call(function, *signals, moves=True, **settings):
    """The result of a call without its warnings. ``moves`` says whether its windows move at each epoch."""
    training = settings.pop('training', {})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*signals, **{'window_size': WINDOW, 'seed': 1, 'show_progress': False,
                                     'training': nmi.Training(use_random_window_offset=moves, **training), **settings})


# ---------------------------------------------------------------------------
# The windows against windows that numpy cuts
# ---------------------------------------------------------------------------

def _counts(train, starts):
    """The spikes of a train in each bin of the windows that start at ``starts``."""
    edges = starts[:, None] + WINDOW / BINS * np.arange(BINS + 1)
    return np.diff(np.searchsorted(train, edges), axis=1).astype(float)


def _by_hand(first, second, others, *, step, lag, moves, drop, i, j):
    """The rows of the pair (i, j) of the recordings ``first`` and ``second`` and those of the recordings ``others``,
    with the number of the windows of the call. The windows start with the latest first spike of the recordings. The
    last one ends no later than their earliest last spike. A window that moves keeps one step free at the end. Every
    recording but the first is read ``lag`` later."""
    recordings = [first, second, *others]
    lags = [0.0] + [lag] * (len(recordings) - 1)
    begins = [min(train[0] for train in recording) for recording in recordings]
    ends = [max(train[-1] for train in recording) for recording in recordings]
    end = min(at - later for at, later in zip(ends, lags)) - (step if moves else 0.0)
    starts = max(begins) + step * np.arange(int(np.floor((end - WINDOW - max(begins)) / step)) + 1)
    rows = [_counts(first[i], starts)[:, None], _counts(second[j], starts + lag)[:, None]]
    rows += [np.stack([_counts(train, starts + lag) for train in recording], axis=1) for recording in others]
    kept = np.all([row.sum(axis=(1, 2)) > 0 for row in rows], axis=0) if drop else np.full(len(starts), True)
    return len(starts), [row[kept] for row in rows]


@BOTH
@pytest.mark.parametrize('drop', [True, False], ids=['silent windows dropped', 'silent windows kept'])
@pytest.mark.parametrize('lag, fraction', [(0.0, 1.0), (0.3, 1.0), (0.3, 0.5)])
@pytest.mark.parametrize('signals', ['one recording', 'two recordings', 'a third signal'])
def test_a_pair_reads_the_windows_of_the_call_in_which_both_neurons_fired(signals, lag, fraction, drop, moves):
    """The estimate of each pair is the one of the rows that numpy cuts. The counts of the result are the windows of
    the call and the windows of the pair."""
    of = lambda trains: nmi.Spikes(trains, drop_empty_windows=drop, **IN_BINS)
    second, others = (X if signals == 'one recording' else Y), ([GIVEN] if signals == 'a third signal' else [])
    pairs = [(0, 1), (2, 0)]
    call = dict(pairwise=pairs, lag=lag, step_fraction=fraction, estimator=GAUSSIAN, moves=moves)
    result = (_call(nmi.conditional_mi, of(X), of(Y), given=of(GIVEN), **call) if others else
              _call(nmi.mi, of(X), *([] if signals == 'one recording' else [of(Y)]), **call))
    counts = (result.details[0]['trainings'].drop_duplicates(['channel_x', 'channel_y']) if others else
              result.repeats)
    kept = []
    for (i, j), estimate, built, retained in zip(pairs, result.repeats['estimate_raw'], counts['n_windows_built'],
                                                 counts['n_windows_retained']):
        n_windows, rows = _by_hand(X, second, others, step=fraction * WINDOW, lag=lag, moves=moves, drop=drop, i=i, j=j)
        assert (built, retained) == (n_windows, len(rows[0]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            settings = dict(estimator=GAUSSIAN, seed=1, show_progress=False)
            alone = (nmi.conditional_mi(*rows[:2], given=rows[2], **settings) if others else
                     nmi.mi(*rows, **settings)).repeats['estimate_raw'].iloc[0]
        assert estimate == pytest.approx(alone, abs=2e-6)
        kept.append(retained)
    assert (len(set(kept)) == 2) == drop


@BOTH
@pytest.mark.parametrize('record, estimator', [(IN_BINS, GAUSSIAN), ({}, KSG)], ids=['counts', 'spike times'])
def test_a_third_neuron_changes_no_pair_of_the_other_two(record, estimator, moves):
    """The third neuron fires in windows in which the first two are silent. It has more spikes in a window than they
    have. It fires between the first and the last spike of the recording, so it does not move the windows."""
    recording = _on_one_clock(X)
    two, three = (_call(nmi.mi, nmi.Spikes(recording[:n], **record), pairwise=[(0, 1)], estimator=estimator,
                        moves=moves).repeats for n in (2, 3))
    assert two.equals(three)


# ---------------------------------------------------------------------------
# A pair and the call of its two trains
# ---------------------------------------------------------------------------

NETWORK = dict(model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1), training=dict(max_epochs=2), device='cpu')
READS = {'counts': (IN_BINS, dict(estimator=GAUSSIAN)), 'spike times': ({}, dict(estimator=KSG)),
         'a network': ({}, NETWORK)}


@BOTH
@pytest.mark.parametrize('shuffle', ['circular', 'block'])
@pytest.mark.parametrize('reads', READS)
@pytest.mark.parametrize('signals', ['one recording', 'two recordings'])
def test_a_pair_is_the_call_of_its_two_trains_on_one_clock(signals, reads, shuffle, moves):
    """The trains start and end together, so the windows of the recording are those of any two of its trains. The
    estimate, the counts and every trial of the permutation test are the same numbers."""
    record, settings = READS[reads]
    x, y = _on_one_clock(X), _on_one_clock(Y)
    settings = dict(settings, moves=moves, permutation=nmi.Permutation(n_permutations=2, shuffle_method=shuffle))
    pairs, second = ([(0, 1), (2, 1)], x) if signals == 'one recording' else ([(0, 0), (2, 1)], y)
    whole = _call(nmi.mi, nmi.Spikes(x, **record), *([] if second is x else [nmi.Spikes(y, **record)]), pairwise=pairs,
                  **settings)
    for row, (i, j) in zip(whole.repeats.to_dict(orient='records'), pairs):
        alone = _call(nmi.mi, nmi.Spikes([x[i]], **record), nmi.Spikes([second[j]], **record), **settings)
        [other] = alone.repeats.to_dict(orient='records')
        same = ['estimate', 'estimate_raw', 'train_mi', 'test_eval_rows', 'n_windows_built', 'n_windows_retained']
        assert {key: row[key] for key in same if key in other} == {key: other[key] for key in same if key in other}
        assert whole.details[0]['null_distribution'][(i, j)] == alone.details[0]['null_distribution']


@BOTH
def test_two_workers_give_the_pairs_of_one(moves):
    settings = dict(pairwise=True, estimator=KSG, moves=moves, permutation=nmi.Permutation(n_permutations=2))
    one, two = (_call(nmi.mi, nmi.Spikes(X), n_workers=n, **settings) for n in (1, 2))
    assert one.repeats.equals(two.repeats)
    assert one.details[0]['null_distribution'] == two.details[0]['null_distribution']


# ---------------------------------------------------------------------------
# The choices that the library fits to a signal
# ---------------------------------------------------------------------------

LABELS = np.stack([np.random.default_rng(k).integers(0, n, 300) for k, n in enumerate((2, 5, 3))], axis=1)


def _plan(*signals, moves):
    """The plan of the windows of one signal or of two."""
    streams = {}
    for name, signal in zip('xy', signals):
        kind = {nmi.Spikes: 'spike', nmi.Categorical: 'categorical'}[type(signal)]
        settings = {key: value for key, value in vars(signal).items() if key != 'data' and value is not None}
        streams[name] = resolve_stream(signal.data, settings.pop('timestamps', None), kind,
                                       {'window_size': 2.0, **settings})
    return RowPlan(streams, shift=moves)


@BOTH
@pytest.mark.parametrize('kind', ['labels', 'spike times'])
def test_the_rows_of_a_pair_have_the_categories_and_the_spike_slots_of_its_channels(kind, moves):
    """The rows of a pair are the rows of its two channels as two signals. The channels of the labels have 2, 5 and 3
    categories. The three trains have different numbers of spikes in their fullest window."""
    recording = _on_one_clock(X)
    of = lambda channels: (nmi.Categorical(LABELS[:, channels]) if kind == 'labels' else
                           nmi.Spikes([recording[k] for k in channels]))
    pairs, widths = PairsOfAPlan(_plan(of([0, 1, 2]), moves=moves), {'one_signal': True}).plans({}), {}
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (0, 2), (1, 2)]
    for i, j, pair in pairs:
        rows, alone = (plan.rows()['windows'] for plan in (pair, _plan(of([i]), of([j]), moves=moves)))
        assert torch.equal(rows['x'], alone['x']) and torch.equal(rows['y'], alone['y'])
        widths.update({i: rows['x'].shape[-1], j: rows['y'].shape[-1]})
    assert widths == {0: 2, 1: 5, 2: 3} if kind == 'labels' else len(set(widths.values())) == 3


@BOTH
def test_a_pair_of_labels_is_the_call_of_its_two_channels(moves):
    """KSG adds its noise to every column of the rows, so a column of zeros for a category of another channel would
    change the estimate."""
    signal = lambda *channels: nmi.Categorical(LABELS[:, channels], encoding_method='probability')
    settings = dict(window_size=4.0, estimator=KSG, moves=moves, permutation=nmi.Permutation(n_permutations=2))
    whole = _call(nmi.mi, signal(0, 1, 2), pairwise=True, **settings)
    for estimate, (i, j) in zip(whole.dataframe['estimate_raw_mean'], [(0, 1), (0, 2), (1, 2)]):
        alone = _call(nmi.mi, signal(i), signal(j), **settings)
        assert estimate == alone.dataframe['estimate_raw_mean'][0]
        assert whole.details[0]['null_distribution_raw'][(i, j)] == alone.details[0]['null_distribution_raw']


@BOTH
def test_a_neuron_that_the_library_leaves_out_is_in_no_pair(moves):
    """The second neuron fires 200 spikes within 0.2 seconds. The matrix keeps a row and a column for it, so the other
    neurons keep their number."""
    recording = _on_one_clock([X[0], np.concatenate([X[1], 50.0 + 0.2 * np.random.default_rng(5).random(200)]), X[2]])
    recording[1].sort()
    bursty = dict(drop_bursty_neurons=True)
    result = _call(nmi.mi, nmi.Spikes(recording, **bursty), pairwise=True, estimator=KSG, moves=moves)
    assert result.dataframe[['channel_x', 'channel_y']].values.tolist() == [[0, 2]]
    alone = _call(nmi.mi, *(nmi.Spikes([recording[k]]) for k in (0, 2)), estimator=KSG, moves=moves)
    assert result.dataframe['estimate_mean'][0] == alone.estimate
    matrix = result.details[0]['estimate_matrix']
    assert matrix.shape == (3, 3) and matrix[0, 2] == alone.estimate and not matrix[1].any()
    with pytest.raises(ValueError, match=re.escape(
            "nmi.Spikes(drop_bursty_neurons=True) leaves out neuron 1 of the signal `x`, so the pair (0, 1) of "
            "pairwise=... has no estimate.")):
        _call(nmi.mi, nmi.Spikes(recording, **bursty), pairwise=[(0, 2), (0, 1)], estimator=KSG, moves=moves)
    with pytest.raises(ValueError, match=re.escape(
            "The signal `x` has 2. nmi.Spikes(drop_bursty_neurons=True) leaves out 1 of them.")):
        _call(nmi.mi, nmi.Spikes([X[2], recording[1]], burst_factor=1.5, **bursty), pairwise=True, estimator=KSG,
              moves=moves)


# ---------------------------------------------------------------------------
# equalize_rows
# ---------------------------------------------------------------------------

@BOTH
@pytest.mark.parametrize('grid', [dict(lag=[0.0, 5.0]), dict(window_size=[0.4, 0.8])], ids=['lags', 'window sizes'])
def test_equal_rows_are_those_of_the_pair_with_the_fewest(grid, moves):
    """Every pair at every point of the grid keeps the first rows of its own, as many as the smallest number of the call
    without ``equalize_rows``. The counts of the result stay those of the recording."""
    settings = dict(pairwise=True, estimator=GAUSSIAN, moves=moves, **grid)
    free, equal = (_call(nmi.mi, nmi.Spikes(X, **IN_BINS), equalize_rows=same, **settings).repeats
                   for same in (False, True))
    assert free['test_eval_rows'].nunique() > 3
    assert set(equal['test_eval_rows']) == {free['test_eval_rows'].min()}
    for column in ('n_windows_built', 'n_windows_retained'):
        assert equal[column].tolist() == free[column].tolist()
    fewest = free['test_eval_rows'].idxmin()
    assert equal['estimate_raw'][fewest] == free['estimate_raw'][fewest]


@BOTH
def test_equal_rows_are_the_first_rows_of_each_pair(moves):
    lags = [0.0, 5.0]
    result = _call(nmi.mi, nmi.Spikes(X, **IN_BINS), nmi.Spikes(Y, **IN_BINS), pairwise=True, lag=lags, moves=moves,
                   equalize_rows=True, estimator=GAUSSIAN).repeats
    for row in result.to_dict(orient='records'):
        lag, i, j = lags[row['config_id']], row['channel_x'], row['channel_y']
        rows = _by_hand(X, Y, [], step=WINDOW, lag=lag, moves=moves, drop=True, i=i, j=j)[1]
        first = _call(nmi.mi, *(part[:row['test_eval_rows']] for part in rows), window_size=None, training={},
                      estimator=GAUSSIAN).repeats['estimate_raw'].iloc[0]
        assert row['estimate_raw'] == pytest.approx(first, abs=2e-6)


# ---------------------------------------------------------------------------
# The messages
# ---------------------------------------------------------------------------

def _about_the_pairs(messages):
    return [text for text in messages if text.startswith('Each pair of channels keeps the windows in which')]


@BOTH
def test_one_message_gives_the_windows_of_the_pair_with_the_fewest(moves):
    """The numbers of the message are those of the windows that numpy cuts. The remedy of the message keeps every
    window, and the call then has no message about dropped windows."""
    call = lambda moves=moves, **record: _call_and_warn(nmi.mi, nmi.Spikes(X, **IN_BINS, **record), moves=moves,
                                                        pairwise=True)
    result, texts, lines = _said(call)
    kept = {(i, j): len(_by_hand(X, X, [], step=WINDOW, lag=0.0, moves=moves, drop=True, i=i, j=j)[1][0])
            for i, j in ((0, 1), (0, 2), (1, 2))}
    built, rows = _by_hand(X, X, [], step=WINDOW, lag=0.0, moves=moves, drop=False, i=0, j=2)
    silent = [int((row.sum(axis=(1, 2)) == 0).sum()) for row in rows]
    assert min(kept, key=kept.get) == (0, 2) and result.repeats['n_windows_retained'].tolist() == list(kept.values())
    [text] = _about_the_pairs(texts)
    assert text == (
        f"Each pair of channels keeps the windows in which each of its spike trains has a spike. The pair (0, 2) keeps "
        f"the fewest, {kept[0, 2]} of {built} windows ({kept[0, 2] / built:.0%}). Neuron 0 of the signal `x` has no "
        f"spike in {silent[0]} of the {built} windows. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent "
        f"windows and estimates the unrestricted quantity. Neuron 2 of the signal `x` has no spike in {silent[1]} of "
        f"the {built} windows. Change the threshold of this warning with "
        f"Evaluation(warn_retained_window_fraction_below=...).")
    assert not _about_the_pairs(lines)
    [check] = [line for line in lines if line.startswith('Data check: ') and 'estimator' in line]
    assert check.startswith(f"Data check: {kept[0, 2]} windows of the pair (0, 2) reach the estimator, ")
    assert 'Every other pair keeps as many windows or more. The scale of all windows of the call is `x` ' in check
    [small] = [text for text in texts if text.startswith('Only ')]
    assert small.startswith(f"Only {kept[0, 2]} windows of the pair (0, 2) reach the estimator, which is fewer than")
    result, texts, lines = _said(lambda: call(drop_empty_windows=False))
    assert not _about_the_pairs(texts + lines) and set(result.repeats['n_windows_retained']) == {built}


def _call_and_warn(function, *signals, moves, evaluation=None, **settings):
    return function(*signals, window_size=WINDOW, estimator=GAUSSIAN, seed=1, show_progress=False,
                    training=nmi.Training(use_random_window_offset=moves), evaluation=evaluation, **settings)


def test_the_message_is_a_line_of_the_log_above_the_threshold():
    evaluation = nmi.Evaluation(warn_retained_window_fraction_below=0.01)
    _, texts, lines = _said(lambda: _call_and_warn(nmi.mi, nmi.Spikes(X, **IN_BINS), pairwise=True, moves=True,
                                                   evaluation=evaluation))
    assert not _about_the_pairs(texts) and len(_about_the_pairs(lines)) == 1


def test_pairs_that_keep_every_window_of_the_call_have_the_message_of_a_call_without_pairs():
    """Two copies of a train fire in the same windows, so a pair drops no window beyond those of the call."""
    _, texts, lines = _said(lambda: _call_and_warn(nmi.mi, nmi.Spikes([X[2], X[2]], **IN_BINS), pairwise=True,
                                                   moves=True))
    assert not _about_the_pairs(texts + lines)
    [line] = [line for line in lines if 'windows were dropped' in line]
    assert re.match(r"\d+ of \d+ windows were dropped \(\d+%\)\. The signal `x` has no spike in \d+ of them\.", line)


@BOTH
@pytest.mark.parametrize('trains', ['one pair', 'two pairs', 'every pair'])
def test_a_pair_without_a_window_stops_the_call(trains, moves):
    """The first neuron fires before 40 s and the second one after 60 s. The list of pairs that the message names
    runs."""
    early, late = X[0][X[0] < 40], X[1][X[1] > 60]
    recording = {'one pair': [early, late, X[2]], 'two pairs': [early, late, X[2], early[early < 30]],
                 'every pair': [early, late]}[trains]
    call = lambda pairs: _call_and_warn(nmi.mi, nmi.Spikes(recording, **IN_BINS), pairwise=pairs, moves=moves)
    error, _, _ = _said(lambda: call(True))
    assert isinstance(error, nmi.InsufficientDataError)
    which = 'the pair (0, 1)' if trains != 'two pairs' else '2 pairs of channels, such as (0, 1)'
    assert str(error).startswith(f"No window is left for {which}. A pair of channels needs a window in which each of "
                                 f"its spike trains has a spike. Neuron 0 of the signal `x` has no spike in ")
    if trains == 'every pair':
        assert 'pairwise=' not in str(error)
    else:
        runs = '[(0, 2), (1, 2)]' if trains == 'one pair' else '[(0, 2), (0, 3)]'
        assert str(error).endswith(f'A list of pairs leaves out a pair without a window, as in pairwise={runs}.')
        assert len(call([(0, 2), (1, 2)]).dataframe) == 2


def test_a_circular_shift_needs_room_in_the_windows_of_each_pair():
    """The windows of X stay where they are, so a trial moves the windows that the pair keeps. The first neuron fires
    in three windows. The range from 0.45 to 0.55 of three windows has no whole number."""
    x = nmi.Continuous(np.random.default_rng(0).normal(size=(400, 2)), sample_rate=100.0)
    y = nmi.Spikes([np.array([0.1, 1.7, 3.9]), np.arange(0.0, 4.0, 0.1)], duration=4.0, **IN_BINS)
    settings = dict(moves=False, permutation=nmi.Permutation(n_permutations=2, min_shift_fraction=0.45))
    with pytest.raises(nmi.InsufficientDataError, match=re.escape('of the 3 windows of `x` in the pair (0, 0). ')):
        _call_and_warn(nmi.mi, x, y, pairwise=True, **settings)


# ---------------------------------------------------------------------------
# The parts below the call
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('route', ['rows', 'unfold', 'unfold, cut', 'grid', 'spikes', 'spikes that stay'])
def test_a_trial_moves_the_first_channel_and_leaves_the_second_in_place(route):
    """The pairs of one recording, for rows built already, for windows cut by sample number, for the first rows of such
    windows and for windows cut on the grid in time. The second channel of each pair and its windows are those of the
    observed estimate."""
    x = np.random.default_rng(0).normal(size=(300, 3))
    if route.startswith('spikes'):
        plan = _plan(nmi.Spikes(X), moves=route == 'spikes')
    elif route == 'rows':
        plan = RowPlan({'x': Stream(x[:, :, None])})
    else:
        stamps = np.arange(300) + np.random.default_rng(1).uniform(-0.1, 0.1, size=300) if route == 'grid' else None
        plan = RowPlan({'x': resolve_stream(x, stamps, 'continuous', {'window_size': 5})}, shift=True)
        plan = plan.first(30) if route == 'unfold, cut' else plan
    context = {'one_signal': True}
    observed = PairsOfAPlan(plan, context).plans({})
    np.random.seed(0)
    trial = PairsOfAPlan(plan, {**context, 'trial': (3, 'circular', 0.1)}).plans({})
    for (i, j, one), (*pair, other) in zip(observed, trial):
        assert pair == [i, j]
        before, after = one.rows()['windows'], other.rows()['windows']
        assert torch.equal(before['y'], after['y'])
        assert before['x'].shape[:2] == after['x'].shape[:2] and not torch.equal(before['x'], after['x'][..., :1])


def test_the_pairs_share_the_times_of_the_call():
    """A pair keeps one bit for each window of the call. A copy for another process has the times of the pair alone."""
    times, marks = np.arange(1000.0), np.arange(1000) % 10 == 3
    chosen = ChosenTimes(times, marks)
    assert chosen._times is times and chosen._bits.nbytes == 125
    np.testing.assert_array_equal(np.asarray(chosen), times[marks])
    copy = pickle.loads(pickle.dumps(chosen))
    assert type(copy) is np.ndarray and copy.tolist() == times[marks].tolist()
