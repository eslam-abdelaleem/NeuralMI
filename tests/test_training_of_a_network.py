# tests/test_training_of_a_network.py
"""The training of a network: the network that a later step reads, the scheduler, the split and the augmentations.

Each class below tests one rule of the reference pages.

- ``coding_precision()`` scores the network that gives the reported estimate. With ``Evaluation(peak_fraction=...)``
  below 1 that network is the one of the conservative epoch.
- A scheduler of the class ``ReduceLROnPlateau`` follows the held-out curve, as ``Training(scheduler='plateau')``.
- A blocked split places its blocks at random. Every row can be held out, and no two blocks touch.
- A blocked split whose blocks have no room in the rows warns and splits the rows at random.
- A call whose split leaves no row to train on stops with a message of the library.
- The last row of an epoch joins the batch before it when it would be a batch of its own.
- ``decoder_recon_loss`` is the loss of the decoders of the best epoch.
- The rotation and the crop of images refuse rows that they cannot use with a message of the library. The blur
  warns once about a kernel of an even size.
- The warnings about the logarithm of the number of scored rows are for the estimator that has this ceiling. The two
  thresholds that only these warnings read have no effect in a call with another estimator.
- A random split warns when a training row that moves each epoch shares samples with a held-out row.

Three classes script the held-out curve of a training, as ``tests/test_best_epoch.py`` does, and record the networks
that each later step reads (``_watch``).
"""
import re
import types
import warnings

import numpy as np
import pytest
import torch
from torch.optim import lr_scheduler

import neural_mi as nmi
from neural_mi.data.rows import RowGeometry
from neural_mi.models.critics import SeparableCritic
from neural_mi.models.embeddings import MLP
from neural_mi.training import trainer as trainer_module
from neural_mi.training.augmentations import apply_augmentations, check_augmentations
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.split import (block_layout, blocks_have_room, create_blocked_split, n_training_batches,
                                      split_rows, training_batches)
from neural_mi.training.trainer import Trainer

N_ROWS, N_TEST = 400, 40          # the default split holds out a tenth of the rows
QUIET = dict(show_progress=False, verbose=False, seed=0, device='cpu', n_workers=1)
SMALL = dict(embedding_dim=4, hidden_dim=8, n_layers=1)
# Two held-out curves in nats. On 40 held-out rows a top must exceed 3 standard errors, sqrt(2 I / 40), to be
# resolved (epochs.stands_above_zero). A top of 1 nat does.
RISING = np.minimum(1.0, np.arange(24) / 12)                       # rises for 12 epochs and stays at 1 nat
PEAKED = np.exp(-0.5 * ((np.arange(24) - 10) / 3.0) ** 2)          # a peak of 1 nat at epoch 10, then a fall


def _signals(rows=N_ROWS, channels=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, channels))
    return x, x + 0.5 * rng.standard_normal((rows, channels))


def _messages(call):
    """What ``call`` returns and the texts of its warnings, each on one line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        value = call()
    return value, [' '.join(str(w.message).split()) for w in caught]


def _fingerprint(network):
    return float(sum(value.detach().double().sum() for value in network.state_dict().values()))


def _training(curve, **settings):
    """A training of one epoch for each value of ``curve``. The default split leaves 321 of the 400 rows to train
    on, and a batch of 128 rows leaves a last batch of 65 rows."""
    return nmi.Training(max_epochs=len(curve), patience=len(curve), batch_size=128, **settings)


def _watch(monkeypatch, curve):
    """Replace the held-out value of each epoch by ``curve`` and record the networks that each step reads.

    ``seen['epochs']`` gets the fingerprints of the critic and of the decoders after each epoch.
    ``seen['reconstruction']`` gets those of the networks that are loaded when the reconstruction loss is read.
    ``seen['later']`` gets the fingerprint of the critic at each evaluation after the training, and
    ``seen['results']`` the results of the training."""
    seen = {'epochs': [], 'reconstruction': [], 'later': [], 'results': None}
    evaluate, train, reconstruction = Trainer.evaluate, Trainer.train, Trainer._reconstruction_loss

    def networks(trainer):
        loaded = (('critic', trainer.model), ('decoder_x', trainer.decoder_x), ('decoder_y', trainer.decoder_y))
        return {name: _fingerprint(network) for name, network in loaded if network is not None}

    def spied_evaluate(trainer, x, y, max_rows):
        if seen['results'] is not None:
            seen['later'].append(networks(trainer)['critic'])
        elif len(y) == N_TEST and len(seen['epochs']) < len(curve):
            seen['epochs'].append(networks(trainer))
            return float(curve[len(seen['epochs']) - 1])
        return evaluate(trainer, x, y, max_rows)

    def spied_train(trainer, dataset, settings):
        run = train(trainer, dataset, settings)
        seen['results'] = run.results
        return run

    def spied_reconstruction(trainer, x, y):
        seen['reconstruction'].append(networks(trainer))
        return reconstruction(trainer, x, y)

    monkeypatch.setattr(Trainer, 'evaluate', spied_evaluate)
    monkeypatch.setattr(Trainer, 'train', spied_train)
    monkeypatch.setattr(Trainer, '_reconstruction_loss', spied_reconstruction)
    return seen


class TestTheNetworkThatCodingPrecisionScores:
    """``reference/USING.md`` says of the levels of ``coding_precision()`` that "the value at $\\tau = 0$ is the
    reported estimate". With ``Evaluation(peak_fraction=...)`` below 1 the reported estimate is the one of the
    conservative epoch, so every level scores the network of that epoch. The held-out curve of these tests rises
    for 12 epochs, so the conservative epoch at half of the peak comes before the best epoch."""

    @staticmethod
    def _precision(monkeypatch, peak_fraction, **settings):
        seen = _watch(monkeypatch, RISING)
        x, y = _signals()
        result = nmi.coding_precision(x, y, corruption_levels=[0.5, 2.0], model=nmi.Model(**SMALL),
                                      training=_training(RISING),
                                      evaluation=nmi.Evaluation(peak_fraction=peak_fraction), **settings, **QUIET)
        rows = result.dataframe
        return result, seen, float(rows.loc[rows['corruption_level'] == 0, 'estimate_mean'].iloc[0])

    @pytest.mark.parametrize('estimator', ['infonce', 'smile'])
    @pytest.mark.parametrize('method', [{'corruption_method': 'rounding'},
                                        {'corruption_method': 'noise', 'n_noise_draws': 3}], ids=['rounding', 'noise'])
    @pytest.mark.parametrize('corrupted_signal', ['x', 'both'])
    def test_every_level_scores_the_network_of_the_conservative_epoch(self, monkeypatch, estimator, method,
                                                                    corrupted_signal):
        result, seen, at_zero = self._precision(monkeypatch, 0.5, estimator=nmi.Estimator(estimator),
                                                corrupted_signal=corrupted_signal, **method)
        best, conservative = seen['results']['best_epoch'], seen['results']['conservative_epoch']
        assert conservative < best
        assert seen['later'] and set(seen['later']) == {seen['epochs'][conservative]['critic']}
        assert seen['epochs'][conservative]['critic'] != seen['epochs'][best]['critic']
        assert at_zero == pytest.approx(result.details[0]['baseline_mi'], rel=1e-9)

    def test_every_level_scores_the_network_of_the_best_epoch_at_the_peak(self, monkeypatch):
        """With ``peak_fraction=1.0`` the reported estimate is the one of the best epoch."""
        result, seen, at_zero = self._precision(monkeypatch, 1.0)
        best = seen['results']['best_epoch']
        assert seen['later'] and set(seen['later']) == {seen['epochs'][best]['critic']}
        assert at_zero == pytest.approx(result.details[0]['baseline_mi'], rel=1e-9)


class _PlateauOfTheCaller(lr_scheduler.ReduceLROnPlateau):
    """A class of the caller that inherits from ``ReduceLROnPlateau``."""


PLATEAUS = ['plateau', lr_scheduler.ReduceLROnPlateau, _PlateauOfTheCaller]


class TestTheSchedulerThatFollowsTheHeldOutCurve:
    """``reference/PARAMETERS.md`` says that ``'plateau'`` follows the held-out curve, and that a key of
    ``scheduler_params`` that the library also sets replaces the value of the library. The trainer steps a
    ``ReduceLROnPlateau`` with the held-out MI of each epoch, a value that rises while the network learns. The
    name and the class are therefore built with the mode ``'max'``."""

    @staticmethod
    def _scheduler(scheduler, **params):
        net = MLP(input_dim=3, hidden_dim=8, embedding_dim=4, n_layers=1)
        settings = {'learning_rate': 1e-3, 'max_epochs': 30, 'scheduler': scheduler, 'scheduler_params': params}
        return build_optimizer_and_scheduler(settings, SeparableCritic(encoder=net))

    @pytest.mark.parametrize('scheduler', PLATEAUS)
    def test_the_name_and_the_class_are_built_for_a_value_that_rises(self, scheduler):
        _, built = self._scheduler(scheduler)
        assert isinstance(built, lr_scheduler.ReduceLROnPlateau) and built.mode == 'max'

    @pytest.mark.parametrize('scheduler', PLATEAUS)
    def test_a_mode_of_the_caller_replaces_the_mode_of_the_library(self, scheduler):
        _, built = self._scheduler(scheduler, mode='min')
        assert built.mode == 'min'

    @pytest.mark.parametrize('scheduler', PLATEAUS)
    def test_the_learning_rate_stays_while_the_held_out_curve_rises(self, scheduler):
        """A curve that rises at every epoch gives no reason to lower the learning rate. After 30 epochs without a
        rise the learning rate is lower."""
        optimizer, built = self._scheduler(scheduler)
        for epoch in range(60):
            trainer_module._step_scheduler(built, 0.05 * epoch)
        assert optimizer.param_groups[0]['lr'] == 1e-3
        for _ in range(30):
            trainer_module._step_scheduler(built, 3.0)
        assert optimizer.param_groups[0]['lr'] < 1e-3

    @pytest.mark.parametrize('settings, forwards, mode', [
        ({}, True, 'max'), ({'mode': 'max'}, True, 'max'), ({'mode': 'min'}, True, 'min'), ({'mode': 'max'}, False, 'max'),
        ({'mode': 'min'}, False, 'min'), ({}, False, 'min')])
    def test_a_class_of_the_caller_that_takes_no_mode_keeps_its_own(self, settings, forwards, mode):
        """A constructor that forwards every keyword takes the mode of the library, unless it passes a mode itself.
        A constructor that takes no keyword is built with the optimiser alone."""
        class Forwards(lr_scheduler.ReduceLROnPlateau):
            def __init__(self, optimizer, **keywords):
                super().__init__(optimizer, **settings, **keywords)

        class TakesNone(lr_scheduler.ReduceLROnPlateau):
            def __init__(self, optimizer):
                super().__init__(optimizer, **settings)

        _, built = self._scheduler(Forwards if forwards else TakesNone)
        assert built.mode == mode

    def test_another_class_gets_the_arguments_of_the_caller_alone(self):
        _, step = self._scheduler(lr_scheduler.StepLR, step_size=5)
        _, cosine = self._scheduler(lr_scheduler.CosineAnnealingLR, T_max=7)
        assert step.step_size == 5 and cosine.T_max == 7

    def test_a_call_with_the_class_returns_the_estimate_of_the_name(self):
        x, y = _signals()

        def estimate(scheduler):
            result = nmi.mi(x, y, model=nmi.Model(**SMALL),
                            training=nmi.Training(max_epochs=30, patience=30, batch_size=128, learning_rate=1e-2,
                                                  scheduler=scheduler), **QUIET)
            return float(result.dataframe['estimate_mean'].iloc[0])

        assert estimate(lr_scheduler.ReduceLROnPlateau) == estimate('plateau')
        assert estimate(_PlateauOfTheCaller) == estimate('plateau')


def _stretches(rows):
    """The number of rows of each stretch of consecutive ``rows``, in the order of the rows."""
    first = np.concatenate([[True], np.diff(np.sort(rows)) > 1])
    return np.diff(np.append(np.flatnonzero(first), len(rows))).tolist()


class TestThePlacesOfTheBlocks:
    """``reference/INTERNALS.md`` says of the stretches that the default split holds out: "Each stretch lies at a
    random place. It can start at the first row and can end at the last one. At least one row that is not held out lies
    between two stretches." """

    @pytest.mark.parametrize('n, train_fraction, n_blocks', [(100, 0.9, 5), (104, 0.9, 5), (100, 0.83, 4), (57, 0.9, 5),
                                                             (60, 0.5, 2), (50, 0.8, 1)])
    def test_every_row_can_be_held_out(self, n, train_fraction, n_blocks):
        """Blocks of one size and blocks of two sizes reach the first and the last row for some of the seeds."""
        held_out = set()
        for seed in range(400):
            _, test = create_blocked_split(n, train_fraction, n_blocks, np.random.RandomState(seed), 0.0)
            held_out |= set(test.tolist())
        assert held_out == set(range(n))

    def test_the_first_and_the_last_row_are_held_out_equally_often(self):
        """The split holds out 10 of 100 rows in five blocks. From 0 to 90 of the other rows lie before a block, and no
        two blocks have the same number of them. The first row is therefore held out with a chance of 5 in 91, as is the
        last row. The counts over 4000 seeds lie within four standard deviations of that chance."""
        seeds, chance = 4000, 5 / 91
        splits = [create_blocked_split(100, 0.9, 5, np.random.RandomState(seed), 0.0)[1] for seed in range(seeds)]
        for row in (0, 99):
            count = sum(row in test for test in splits)
            assert abs(count - seeds * chance) < 4 * np.sqrt(seeds * chance * (1 - chance)), (row, count)

    def test_the_blocks_have_the_sizes_of_the_layout_and_the_gap_on_each_side(self):
        """The held-out rows form ``k`` stretches with the sizes of the layout, so no two blocks touch. The training
        rows are the rows that lie further than the gap from every held-out row."""
        checked = 0
        for n in range(5, 125, 7):
            for train_fraction in (0.2, 0.5, 0.8, 0.83, 0.9):
                for n_blocks in (1, 2, 3, 5, 8, 13):
                    n_test, k, block, _ = block_layout(n, train_fraction, n_blocks, 0.0)
                    if n_test in (0, n) or not blocks_have_room(n, n_test, k):
                        continue
                    longer = n_test - k * block

                    def split(seed, gap_fraction):
                        return create_blocked_split(n, train_fraction, n_blocks, np.random.RandomState(seed),
                                                    gap_fraction)

                    for seed in range(3):
                        train, test = split(seed, 0.0)
                        assert sorted(_stretches(test)) == [block] * (k - longer) + [block + 1] * longer
                        assert sorted(train.tolist() + test.tolist()) == list(range(n))
                        distance = np.abs(np.arange(n)[:, None] - test).min(axis=1)
                        for gap_fraction in (0.5, 1.0):
                            gap = block_layout(n, train_fraction, n_blocks, gap_fraction)[3]
                            expected = np.flatnonzero(distance > gap)
                            if not len(expected):
                                with pytest.raises(ValueError, match='no row is left to train on'):
                                    split(seed, gap_fraction)
                                continue
                            with_gap, same = split(seed, gap_fraction)
                            assert np.array_equal(with_gap, expected) and np.array_equal(same, test)
                            checked += 1
        assert checked > 1000


class TestABlockedSplitWhoseBlocksHaveNoRoom:
    """``reference/MESSAGES.md`` says: "The requested blocks do not fit the dataset, so the split fell back to a
    random split." At least one row that is not held out lies between two blocks, so ``k`` blocks have room when at
    least ``k - 1`` rows are not held out."""

    NO_ROOM = "Split(split_method='blocked') cannot place its held-out blocks in these rows"

    def test_the_split_is_random_exactly_when_the_blocks_have_no_room(self):
        """Every combination returns a split or the refusal of the library that no row is left to train on. When the
        share of training rows is below one row, every row is held out. No block needs a place then, so the split
        gives no warning."""
        outcomes = {'blocks': 0, 'random': 0, 'refused': 0, 'every row held out': 0}
        for n in range(2, 61):
            for train_fraction in (0.1, 0.2, 0.5, 0.8, 0.9):
                for n_blocks in (1, 2, 3, 5, 8, 13, 30, 100):
                    for gap_fraction in (0.0, 0.5):
                        n_test, k, _, _ = block_layout(n, train_fraction, n_blocks, gap_fraction)
                        if n_test == 0:
                            continue
                        fits = n - n_test >= k - 1
                        try:
                            (train, test), messages = _messages(lambda: create_blocked_split(
                                n, train_fraction, n_blocks, np.random.RandomState(0), split_gap_fraction=gap_fraction))
                        except ValueError as error:
                            assert fits and 'no row is left to train on' in str(error)
                            outcomes['refused'] += 1
                            continue
                        if n_test == n:
                            assert len(train) == 0 and test.tolist() == list(range(n)) and not messages
                            outcomes['every row held out'] += 1
                            continue
                        assert any(self.NO_ROOM in message for message in messages) == (not fits)
                        assert len(test) == n_test and len(set(test)) == n_test and not set(train) & set(test)
                        if not fits:
                            assert len(train) + len(test) == n
                        outcomes['blocks' if fits else 'random'] += 1
        assert all(outcomes.values())

    @pytest.mark.parametrize('n_blocks, fits', [(5, True), (20, True), (21, True), (22, False), (40, False),
                                                (50, False), (200, False)])
    def test_a_call_on_each_side_of_the_bound_runs(self, n_blocks, fits):
        """100 rows with 80 held out. The 20 other rows lie between 21 blocks at most. More blocks than held-out rows
        are 80 blocks."""
        x, y = _signals(rows=100)
        result, messages = _messages(lambda: nmi.mi(
            x, y, split=nmi.Split(train_fraction=0.2, n_test_blocks=n_blocks, split_gap_fraction=0.0),
            model=nmi.Model(**SMALL), training=nmi.Training(max_epochs=2, batch_size=16), **QUIET))
        assert np.isfinite(result.dataframe['estimate_mean'].iloc[0])
        assert any(self.NO_ROOM in message for message in messages) == (not fits)

    OPENING = "The random split of this call draws the held-out rows from rows that share samples."
    OF_THE_RANDOM_SPLIT = "Split(split_method='random') draws the held-out rows from rows that share samples."

    @pytest.mark.parametrize('settings, moving, shares', [
        ({'window_size': 10}, True, "the row before it when that row is in training"),
        ({'window_size': 10}, False, None),
        ({'window_size': 10, 'step_size': 5}, True, "up to 3 rows around it"),
        ({'window_size': 10, 'step_size': 5}, False, "up to 2 rows around it"),
        ({'window_size': 1}, True, None),
    ])
    def test_a_call_whose_rows_share_samples_gets_the_warning_of_a_random_split(self, settings, moving, shares):
        """``reference/INTERNALS.md`` says of the split of the trainer: "Its random split warns when rows share
        samples". 501 blocks have no room in the rows of each of these calls."""
        x, y = _signals(rows=1000)
        _, messages = _messages(lambda: nmi.mi(
            x, y, split=nmi.Split(train_fraction=0.2, n_test_blocks=501), model=nmi.Model(**SMALL),
            training=nmi.Training(max_epochs=1, batch_size=16, use_random_window_offset=moving), **settings, **QUIET))
        assert any(self.NO_ROOM in message for message in messages)
        said = [message for message in messages if "draws the held-out rows from rows that share samples" in message]
        assert len(said) == (0 if shares is None else 1)
        if said:
            assert said[0].startswith(self.OPENING) and f"shares samples with {shares}" in said[0]

    def test_a_split_without_room_is_the_random_split_of_the_same_seed(self):
        """The random split has one home, so a call without room for its blocks holds out the rows of a call with
        ``Split(split_method='random')`` and returns its estimate."""
        x, y = _signals(rows=100)
        estimates = []
        for split in (nmi.Split(train_fraction=0.2, n_test_blocks=60), nmi.Split(train_fraction=0.2, split_method='random')):
            result, _ = _messages(lambda: nmi.mi(x, y, split=split, model=nmi.Model(**SMALL),
                                                 training=nmi.Training(max_epochs=2, batch_size=16), **QUIET))
            estimates.append(result.dataframe['estimate_mean'].iloc[0])
        assert estimates[0] == estimates[1]
        for seed in range(5):
            crowded, random = (_messages(lambda: split_rows(100, settings, rng=np.random.RandomState(seed)))[0] for settings in
                               ({'n_test_blocks': 100, 'train_fraction': 0.2}, {'split_method': 'random', 'train_fraction': 0.2}))
            assert all(np.array_equal(a, b) for a, b in zip(crowded, random))

    def test_its_warning_is_the_one_of_a_random_split_without_the_setting(self):
        """The call set ``'blocked'``, so the message neither names ``'random'`` nor advises ``'blocked'``."""
        advice = " Split(split_method='blocked') holds out contiguous blocks with a gap around each."
        for step in (1, 2, 5, 10):
            for span in (1, 2, 5, 10, 12):
                for moves in (False, True):
                    said = {}
                    for method in ('random', 'blocked'):
                        settings = {'split_method': method, 'n_test_blocks': 100, 'train_fraction': 0.2,
                                    'use_random_window_offset': moves}
                        _, messages = _messages(lambda: split_rows(
                            100, settings, rows=RowGeometry(float(step), float(span)),
                            shifter=types.SimpleNamespace(largest_shift=step - 1), rng=np.random.RandomState(0)))
                        said[method] = [m for m in messages if "draws the held-out rows from rows" in m]
                    expected = [m.replace(self.OF_THE_RANDOM_SPLIT, self.OPENING).replace(advice, '')
                                for m in said['random']]
                    assert said['blocked'] == expected, (step, span, moves)


class TestASplitThatLeavesNoRowToTrainOn:
    """The library refuses what it cannot do and gives the reason. A gap that leaves no training row is refused with
    the words "so no row is left to train on". A share of training rows below one row leaves none either. The call
    then stops with the same words under both splits. ``dimensionality()`` splits the rows once for all its fits. Its
    split gives the same message."""

    NO_ROOM = TestABlockedSplitWhoseBlocksHaveNoRoom.NO_ROOM
    CALLS = {
        'mi': lambda x, y, **settings: nmi.mi(x, y, **settings),
        'mi of pairs': lambda x, y, **settings: nmi.mi(x, y, pairwise=True, **settings),
        'mi with a permutation test': lambda x, y, **settings: nmi.mi(
            x, y, permutation=nmi.Permutation(n_permutations=2, warn_permutations_below=1), **settings),
        'mi with the rigorous correction': lambda x, y, **settings: nmi.mi(
            x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2), **settings),
        'conditional_mi': lambda x, y, **settings: nmi.conditional_mi(x, y, given=y[:, :1], **settings),
        'transfer_entropy': lambda x, y, **settings: nmi.transfer_entropy(source=x, target=y, history_window=1, **settings),
        'coding_precision': lambda x, y, **settings: nmi.coding_precision(x, y, corruption_levels=[0.5], **settings),
    }
    # The labels of the estimate that the error stops, for a call of several estimates.
    STOPPED = {'mi of pairs': 'channel_x=0, channel_y=0', 'mi with the rigorous correction': 'n_chunks=1, chunk_id=0',
               'conditional_mi': "term='mi_xw_y'", 'transfer_entropy': "term='mi_both_pasts_target_future'"}

    @staticmethod
    def _refusal(call, rows, **split):
        """The text of the ValueError of a call on ``rows`` rows and the texts of its warnings."""
        x, y = _signals(rows=rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(ValueError) as stopped:
                call(x, y, split=nmi.Split(**split), model=nmi.Model(**SMALL), training=nmi.Training(max_epochs=1), **QUIET)
        return ' '.join(str(stopped.value).split()), [' '.join(str(w.message).split()) for w in caught]

    @pytest.mark.parametrize('split_method', ['blocked', 'random'])
    @pytest.mark.parametrize('name', CALLS)
    def test_the_call_stops_with_the_reason(self, name, split_method):
        """Transfer entropy builds 14 rows from 15 samples with a history of one sample."""
        text, messages = self._refusal(self.CALLS[name], 15, train_fraction=0.05, split_method=split_method)
        rows = 14 if name == 'transfer_entropy' else 15
        named = f"The estimate of {self.STOPPED[name]} cannot be made. " if name in self.STOPPED else ''
        assert text == (f"{named}Split(train_fraction=0.05) of {rows} rows is less than one row, so no row is left to "
                        f"train on. A larger Split(train_fraction=...) or more data leaves training rows.")
        assert not any(self.NO_ROOM in message for message in messages)

    @pytest.mark.parametrize('split_method', ['blocked', 'random'])
    def test_one_row_has_no_share_to_train_on(self, split_method):
        """No share below 1 of one row is a row, so the message advises more data alone."""
        text, _ = self._refusal(self.CALLS['mi'], 1, split_method=split_method)
        assert text == ("Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data "
                        "leaves training rows.")

    @pytest.mark.parametrize('rows, train_fraction, trains', [(15, 0.066, False), (15, 0.067, True), (10, 0.1, True),
                                                              (10, 0.099, False)])
    def test_a_share_of_one_row_trains(self, rows, train_fraction, trains):
        """0.066 of 15 rows is 0.99 rows and 0.067 is 1.005 rows. A tenth of 10 rows is one row."""
        split = dict(train_fraction=train_fraction, split_method='random')
        if not trains:
            assert 'so no row is left to train on' in self._refusal(self.CALLS['mi'], rows, **split)[0]
            return
        x, y = _signals(rows=rows)
        result, _ = _messages(lambda: nmi.mi(x, y, split=nmi.Split(**split), model=nmi.Model(**SMALL),
                                             training=nmi.Training(max_epochs=1), **QUIET))
        assert np.isfinite(result.dataframe['estimate_mean'].iloc[0])

    @pytest.mark.parametrize('rows', [15, 300])
    @pytest.mark.parametrize('split_method', ['blocked', 'random'])
    def test_the_one_split_of_dimensionality_gives_the_same_reason(self, split_method, rows):
        """dimensionality() splits its rows once for all its fits, before a fit starts."""
        def call(x, y, model, **settings):
            return nmi.dimensionality(x, y, embedding_dims=[1], reference_dim=2, n_restarts=1,
                                      model=nmi.Model(hidden_dim=8, n_layers=1), **settings)
        text, messages = self._refusal(call, rows, train_fraction=0.003, split_method=split_method)
        assert text == (f"Split(train_fraction=0.003) of {rows} rows is less than one row, so no row is left to train on. "
                        "A larger Split(train_fraction=...) or more data leaves training rows.")
        assert not any(self.NO_ROOM in message for message in messages)

    def test_an_estimator_without_a_network_reads_every_row(self):
        x, y = _signals(rows=15)
        result, _ = _messages(lambda: nmi.mi(x, y, estimator=nmi.Estimator('ksg'), split=nmi.Split(train_fraction=0.05),
                                             **QUIET))
        assert np.isfinite(result.dataframe['estimate_mean'].iloc[0])


class TestALastRowOfAnEpoch:
    """144 rows leave 129 training rows under a random split. The batches of 128 rows leave one row over. It joins the
    batch before it, because an estimator has no negative in a batch of one row."""

    @pytest.mark.parametrize('batch_size', [2, 3, 7, 16])
    def test_no_batch_has_one_row_and_every_row_trains(self, batch_size):
        for n_rows in range(2, 60):
            order = torch.randperm(n_rows)
            batches = training_batches(order, batch_size)
            assert torch.equal(torch.cat(batches), order)
            assert len(batches) == n_training_batches(n_rows, batch_size)
            assert all(len(batch) == batch_size for batch in batches[:-1])
            assert 2 <= len(batches[-1]) <= batch_size + 1

    @pytest.mark.parametrize('settings', [
        {'estimator': nmi.Estimator('infonce')}, {'estimator': nmi.Estimator('smile')},
        {'estimator': nmi.Estimator('tuba')}, {'estimator': nmi.Estimator('nwj')},
        {'model': nmi.Model(norm_layer='batch', **SMALL)}], ids=['infonce', 'smile', 'tuba', 'nwj', 'batch norm'])
    def test_every_estimator_and_the_batch_norm_train(self, monkeypatch, settings):
        sizes = []
        step = Trainer._step
        monkeypatch.setattr(Trainer, '_step', lambda self, dataset, rows, scaler:
                            sizes.append(len(rows)) or step(self, dataset, rows, scaler))
        result, messages = _messages(lambda: nmi.mi(
            *_signals(rows=144), split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=4),
            **{'model': nmi.Model(**SMALL), **settings}, **QUIET))
        assert np.isfinite(result.estimate)
        assert not any('failed to train' in message for message in messages)
        assert sizes == [129] * 4


class TestTheDecodersOfTheBestEpoch:
    """``reference/USING.md`` says that "`decoder_recon_loss` in `repeats` is the weighted reconstruction term at
    the best epoch". A decoder trains with the critic, so the loss reads the decoders of the best epoch. The
    held-out curve of these tests has its peak at epoch 10 of 24, so the best epoch is not the last one."""

    @pytest.mark.parametrize('settings', [{}, {'evaluation': nmi.Evaluation(peak_fraction=0.5)},
                                          {'evaluation': nmi.Evaluation(epoch_selection_method='peak')},
                                          {'estimator': nmi.Estimator('smile')},
                                          {'model': {'use_variational': True}}],
                             ids=['default', 'peak_fraction', 'peak', 'smile', 'variational'])
    def test_the_reported_loss_reads_the_decoders_of_the_best_epoch(self, monkeypatch, settings):
        seen = _watch(monkeypatch, PEAKED)
        x, y = _signals()
        settings = dict(settings)
        model = nmi.Model(use_decoder=True, reconstruction_weight=0.5, **SMALL, **settings.pop('model', {}))
        result = nmi.mi(x, y, model=model, training=_training(PEAKED, learning_rate=1e-2), **settings, **QUIET)
        best = seen['results']['best_epoch']
        at_best, at_last, read = seen['epochs'][best], seen['epochs'][-1], seen['reconstruction'][-1]
        assert best < len(PEAKED) - 1
        assert at_best['decoder_x'] != at_last['decoder_x'] and at_best['decoder_y'] != at_last['decoder_y']
        assert read == at_best
        assert np.isfinite(result.repeats['decoder_recon_loss']).all()


class TestTheAugmentationsOfImages:
    """The library refuses only what it cannot do, and the message gives the reason. A rotation by a multiple of
    90 degrees keeps the shape of a row only when the row is square. A reflection pads a side by less than its
    length. A kernel of an even size cannot centre on its sample, so the blur runs with a kernel one larger and
    the call warns once."""

    ROTATION = (r"The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps "
                r"its shape under such a rotation only when its height equals its width. The rows have a height of "
                r"{height} and a width of {width}\.")
    CROP = (r"The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the "
            r"height and the width of the rows. The padding is {padding} and the rows have a height of {height} and "
            r"a width of {width}\.")
    BLUR = ("The augmentation 'gaussian_blur' of nmi.Training({setting}=...) has kernel_size={size}. A kernel of an "
            "even size cannot centre on its sample, so a kernel of {larger} takes its place.")

    @staticmethod
    def _batch(height, width):
        torch.manual_seed(5)
        return torch.randn(8, 2, height, width)

    @staticmethod
    def _images(height, width):
        """300 images of one channel that mix three values, and a signal of the three values with noise."""
        rng = np.random.default_rng(86)
        latent, patterns = rng.standard_normal((300, 3)), rng.standard_normal((3, height, width))
        image = np.einsum('nk,khw->nhw', latent, patterns)[:, None] + 0.5 * rng.standard_normal((300, 1, height, width))
        return image.astype(np.float32), (latent + 0.5 * rng.standard_normal((300, 3))).astype(np.float32)

    def _call(self, height, width, **augmentations):
        x, y = self._images(height, width)
        training = nmi.Training(max_epochs=2, batch_size=64, augmentation_params_x=augmentations,
                                augmentation_params_y={})
        return _messages(lambda: nmi.mi(x, y, model=nmi.Model(encoder='cnn2d', encoder_y='mlp'), training=training,
                                        **QUIET))

    @pytest.mark.parametrize('height, width', [(5, 5), (1, 1), (6, 6)])
    def test_the_rotation_runs_on_square_rows(self, height, width):
        batch = self._batch(height, width)
        assert apply_augmentations(batch.clone(), {'random_rotation_90': True}).shape == batch.shape

    @pytest.mark.parametrize('height, width', [(6, 10), (10, 6), (1, 3)])
    def test_the_rotation_refuses_rows_that_are_not_square(self, height, width):
        with pytest.raises(ValueError, match=self.ROTATION.format(height=height, width=width)):
            apply_augmentations(self._batch(height, width), {'random_rotation_90': True})

    @pytest.mark.parametrize('padding, height, width', [(0, 6, 10), (3, 4, 4), (5, 6, 10), (5, 10, 6)])
    def test_the_crop_runs_with_a_padding_below_both_sides(self, padding, height, width):
        batch = self._batch(height, width)
        assert apply_augmentations(batch.clone(), {'random_crop': {'padding': padding}}).shape == batch.shape

    @pytest.mark.parametrize('padding, height, width', [(4, 4, 4), (6, 6, 10), (6, 10, 6), (10, 6, 10)])
    def test_the_crop_refuses_a_padding_that_a_side_cannot_reflect(self, padding, height, width):
        with pytest.raises(ValueError, match=self.CROP.format(padding=padding, height=height, width=width)):
            apply_augmentations(self._batch(height, width), {'random_crop': {'padding': padding}})

    @pytest.mark.parametrize('size', [2, 4, 6])
    def test_a_blur_with_an_even_kernel_is_the_blur_with_the_kernel_one_larger(self, size):
        batch = self._batch(6, 10)
        even, messages = _messages(lambda: apply_augmentations(batch.clone(), {'gaussian_blur': {'kernel_size': size}}))
        assert torch.equal(even, apply_augmentations(batch.clone(), {'gaussian_blur': {'kernel_size': size + 1}}))
        assert messages == []

    @pytest.mark.parametrize('setting', ['augmentation_params', 'augmentation_params_x', 'augmentation_params_y'])
    def test_the_check_of_the_settings_warns_about_an_even_kernel(self, setting):
        _, messages = _messages(lambda: check_augmentations(setting, {'gaussian_blur': {'kernel_size': 4}}))
        assert messages == [self.BLUR.format(setting=setting, size=4, larger=5)]
        for odd in ({'gaussian_blur': True}, {'gaussian_blur': {'kernel_size': 5}}, {'gaussian_blur': {'sigma': 2.0}}):
            assert _messages(lambda: check_augmentations(setting, odd))[1] == []

    def test_a_call_with_an_even_kernel_warns_once_and_runs_as_with_the_kernel_one_larger(self):
        even, messages = self._call(6, 10, gaussian_blur={'kernel_size': 4})
        odd, _ = self._call(6, 10, gaussian_blur={'kernel_size': 5})
        said = [message for message in messages if "'gaussian_blur'" in message]
        assert said == [self.BLUR.format(setting='augmentation_params_x', size=4, larger=5)]
        assert even.dataframe['estimate_mean'].iloc[0] == odd.dataframe['estimate_mean'].iloc[0]

    def test_a_call_gets_the_refusal_of_the_rotation_and_of_the_crop(self):
        with pytest.raises(ValueError, match=self.ROTATION.format(height=6, width=10)):
            self._call(6, 10, random_rotation_90=True)
        with pytest.raises(ValueError, match=self.CROP.format(padding=4, height=4, width=4)):
            self._call(4, 4, random_crop=True)
        for height, width, augmentation in ((6, 6, {'random_rotation_90': True}), (6, 10, {'random_crop': True})):
            result, _ = self._call(height, width, **augmentation)
            assert np.isfinite(result.dataframe['estimate_mean'].iloc[0])


class TestTheWarningOfACurveNearItsCeiling:
    """``reference/USING.md`` gives the ceiling of InfoNCE as the logarithm of the rows that an evaluation scores
    and gives none for SMILE. ``reference/MESSAGES.md`` says of the warning that "the top of the curve may then be
    the ceiling rather than the information". The warning is therefore for an estimator that has the ceiling. The
    held-out curve of these tests lies at 97 % of the logarithm of the 40 held-out rows at every epoch."""

    NEAR = np.full(20, 0.97 * np.log(N_TEST))

    @pytest.mark.parametrize('method', ['plateau_start', 'peak'])
    @pytest.mark.parametrize('estimator', ['infonce', 'smile', 'tuba', 'nwj'])
    def test_only_an_estimator_with_the_ceiling_gets_the_warning(self, monkeypatch, estimator, method):
        _watch(monkeypatch, self.NEAR)
        x, y = _signals()
        result, messages = _messages(lambda: nmi.mi(
            x, y, estimator=nmi.Estimator(estimator), model=nmi.Model(**SMALL), training=_training(self.NEAR),
            evaluation=nmi.Evaluation(epoch_selection_method=method), **QUIET))
        said = [message for message in messages if message.startswith("The chosen epoch may be unreliable.")]
        assert len(said) == (1 if estimator == 'infonce' else 0)
        assert result.repeats['saturated_epoch_fraction'].iloc[0] == 1.0


ESTIMATORS_OF_A_CRITIC = ('infonce', 'smile', 'tuba', 'nwj')


class TestTheCeilingOfALadderAndOfADimension:
    """``reference/USING.md`` says that a fit is unreliable when "a value of $\\gamma$ in the fit lies at the ceiling
    of its estimator". Its table of the estimators gives a ceiling for InfoNCE alone. ``reference/THEORY.md``
    requires of a reported dimension "that the plateau comes from the data rather than from a ceiling".

    Each call sets ``warn_ceiling_fraction_above`` to 0.01, so every value of these tests lies above the threshold.
    A fit of another estimator than InfoNCE is reliable exactly when its other three checks pass."""

    LOW = 0.01

    @staticmethod
    def _data():
        """Rows on which every gamma of the ladder resolves."""
        rng = np.random.default_rng(1)
        z = rng.normal(size=(4000, 2))
        return (z + 0.6 * rng.normal(size=z.shape), z + 0.6 * rng.normal(size=z.shape), rng.normal(size=z.shape))

    def _ladder(self, call, **settings):
        """Each fit of a rigorous call and the messages of its ladders about the ceiling."""
        result, messages = _messages(lambda: call(
            rigorous=nmi.Rigorous(n_chunks=[1, 2, 3], min_fit_points=2),
            model=nmi.Model(embedding_dim=4, hidden_dim=32),
            training=nmi.Training(max_epochs=20, patience=20),
            evaluation=nmi.Evaluation(warn_ceiling_fraction_above=self.LOW), **settings, **QUIET))
        about = [message for message in messages if message.startswith('Fit for') and
                 ('train_ceiling_fraction of the rungs' in message or 'are ceiling-saturated' in message)]
        return [row for _, row in result.repeats.iterrows()], about

    @staticmethod
    def _other_checks(row):
        return bool(row['has_enough_fit_points'] and row['is_linear'] and not row['has_high_leverage'])

    @pytest.mark.parametrize('estimator', ESTIMATORS_OF_A_CRITIC)
    def test_only_a_ladder_of_an_estimator_with_the_ceiling_is_saturated(self, estimator):
        x, y, _ = self._data()
        (row,), about = self._ladder(lambda **settings: nmi.mi(x, y, **settings), estimator=nmi.Estimator(estimator))
        if estimator == 'infonce':
            assert list(row['saturated_gammas']) == list(row['n_chunks_used'])
            assert not row['is_reliable'] and len(about) == 2
        else:
            assert list(row['saturated_gammas']) == [] and about == []
            assert row['is_reliable'] == self._other_checks(row)

    @pytest.mark.parametrize('estimator', ['infonce', 'smile'])
    def test_the_ladder_of_a_quantity_of_two_terms_follows_the_same_rule(self, estimator):
        x, y, z = self._data()
        (row,), about = self._ladder(lambda **settings: nmi.conditional_mi(x, y, given=z, **settings),
                                     estimator=nmi.Estimator(estimator))
        assert bool(len(row['saturated_gammas'])) == bool(about) == (estimator == 'infonce')

    def test_each_ladder_of_a_grid_reads_its_own_estimator(self):
        x, y, _ = self._data()
        rows, about = self._ladder(lambda **settings: nmi.mi(x, y, sweep_grid={'estimator': ['smile', 'infonce']},
                                                             **settings))
        saturated = {row['estimator']: list(row['saturated_gammas']) for row in rows}
        assert saturated['smile'] == [] and saturated['infonce'] != []
        assert len(about) == 2 and all("'estimator': 'infonce'" in message for message in about)

    @pytest.mark.parametrize('estimator', ESTIMATORS_OF_A_CRITIC)
    def test_only_a_dimension_of_an_estimator_with_the_ceiling_warns(self, estimator):
        x, y = _signals(channels=2)
        _, messages = _messages(lambda: nmi.dimensionality(
            x, y, embedding_dims=[1, 2], reference_dim=3, n_restarts=1, estimator=nmi.Estimator(estimator),
            training=nmi.Training(max_epochs=30), evaluation=nmi.Evaluation(warn_ceiling_fraction_above=self.LOW),
            **QUIET))
        said = [message for message in messages if 'is near its evaluation ceiling' in message]
        assert len(said) == (1 if estimator == 'infonce' else 0)


class TestTheThresholdsOfTheCeiling:
    """A setting that the call does not read gives a warning that names it. Only the warnings about the ceiling read
    ``warn_ceiling_fraction_above`` and ``warn_saturated_epoch_fraction_above`` of ``nmi.Evaluation``. The setting
    ``saturated_above_ceiling_fraction`` also determines the column ``saturated_epoch_fraction`` of the result, so a
    call with every estimator of a critic reads it."""

    BOTH = ("These settings have no effect in this call and are ignored: Evaluation(warn_ceiling_fraction_above=...) "
            "and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only).")
    CALLS = {'mi': {}, 'dimensionality': dict(embedding_dims=[1], reference_dim=2, n_restarts=1),
             'coding_precision': dict(corruption_levels=[0.5])}

    @staticmethod
    def _without_effect(name, **settings):
        x, y = _signals(channels=2)
        _, messages = _messages(lambda: getattr(nmi, name)(x, y, training=nmi.Training(max_epochs=1), **settings,
                                                           **QUIET))
        return [message for message in messages if message.startswith("These settings have no effect")]

    @pytest.mark.parametrize('name', sorted(CALLS))
    @pytest.mark.parametrize('estimator', [None, *ESTIMATORS_OF_A_CRITIC])
    def test_a_call_names_the_two_that_it_does_not_read(self, estimator, name):
        settings = dict(self.CALLS[name], **({} if estimator is None else {'estimator': nmi.Estimator(estimator)}))
        said = self._without_effect(name, evaluation=nmi.Evaluation(
            warn_ceiling_fraction_above=0.85, saturated_above_ceiling_fraction=0.9,
            warn_saturated_epoch_fraction_above=0.5), **settings)
        assert said == ([] if estimator in (None, 'infonce') else [self.BOTH])

    def test_a_grid_reads_them_when_one_of_its_estimators_does(self):
        written = nmi.Evaluation(warn_ceiling_fraction_above=0.7, warn_saturated_epoch_fraction_above=0.7)
        assert self._without_effect('mi', evaluation=written, sweep_grid={'estimator': ['smile', 'infonce']}) == []
        assert self._without_effect('mi', evaluation=written, sweep_grid={'estimator': ['smile', 'nwj']}) == [self.BOTH]

    @pytest.mark.parametrize('key', ['warn_ceiling_fraction_above', 'warn_saturated_epoch_fraction_above'])
    def test_a_grid_over_one_of_them_is_refused_without_the_ceiling(self, key):
        assert self._without_effect('mi', sweep_grid={key: [0.5, 0.7]}) == []
        nowhere = f"nothing in this call reads Evaluation({key}=...) (Estimator('infonce') only)"
        with pytest.raises(ValueError, match=re.escape(nowhere)):
            self._without_effect('mi', estimator=nmi.Estimator('smile'), sweep_grid={key: [0.5, 0.7]})

    def test_the_fraction_of_the_epochs_reads_the_third_for_every_estimator(self, monkeypatch):
        x, y = _signals()
        shares = {}
        for fraction in (0.5, 2.0):
            with monkeypatch.context() as patch:
                _watch(patch, np.full(5, 0.97 * np.log(N_TEST)))
                result, _ = _messages(lambda: nmi.mi(
                    x, y, estimator=nmi.Estimator('smile'), model=nmi.Model(**SMALL), training=_training(np.zeros(5)),
                    evaluation=nmi.Evaluation(saturated_above_ceiling_fraction=fraction), **QUIET))
            shares[fraction] = result.repeats['saturated_epoch_fraction'].iloc[0]
        assert shares == {0.5: 1.0, 2.0: 0.0}


class TestARandomSplitOfRowsThatMove:
    """``reference/INTERNALS.md`` says: "A training row that moves each epoch reaches further by up to the largest
    shift that its shifter draws." The reach of a row is then its span plus this shift, as in the warning of the
    blocked split. A held-out row shares samples with each training row before it within this reach and with each row
    after it within the span."""

    LEAK = "Split(split_method='random') draws the held-out rows from rows that share samples."
    MOVES = "A training row moves by up to {shift} each epoch, so it reaches {reach} from the start of its place."

    @staticmethod
    def _named(message):
        found = re.search(r"shares samples with up to (\d+) rows around it", message)
        if found:
            return int(found.group(1))
        return 1 if "shares samples with the row before it when that row is in training" in message else None

    def test_the_warning_names_the_rows_within_the_reach(self):
        """The number is the count of the rows that share a sample with a held-out row at a shift of whole samples."""
        for step in (1, 2, 3, 5, 10):
            for span in (1, 2, 3, 5, 6, 10, 12, 30):
                for shift in {0, step - 1}:
                    held_out = set(range(100 * step, 100 * step + span))
                    within = sum(any(held_out & set(range(row * step + moved, row * step + moved + span))
                                     for moved in range(shift + 1)) for row in range(60, 141) if row != 100)
                    settings = {'split_method': 'random', 'use_random_window_offset': True}
                    _, messages = _messages(lambda: split_rows(
                        200, settings, rows=RowGeometry(float(step), float(span)),
                        shifter=types.SimpleNamespace(largest_shift=shift), rng=np.random.RandomState(0)))
                    said = [message for message in messages if message.startswith(self.LEAK)]
                    assert len(said) == (1 if within else 0), (step, span, shift)
                    if within:
                        assert self._named(said[0]) == within, (step, span, shift)
                        assert (self.MOVES.format(shift=shift, reach=span + shift) in said[0]) == (shift > 0)

    @pytest.mark.parametrize('use_random_window_offset', [True, False])
    def test_a_shifter_that_cannot_move_leaves_the_reach_at_the_span(self, use_random_window_offset):
        """The shifter says how far the training rows move. Rows that start one sample apart stay in place, because a
        shift is a whole number of samples below one step."""
        settings = {'split_method': 'random', 'use_random_window_offset': use_random_window_offset}
        _, messages = _messages(lambda: split_rows(200, settings, rows=RowGeometry(1.0, 1.0),
                                                   shifter=types.SimpleNamespace(largest_shift=0),
                                                   rng=np.random.RandomState(0)))
        assert not any(message.startswith(self.LEAK) for message in messages)

    @pytest.mark.parametrize('settings, moving, shift, reach, named', [
        ({'window_size': 10}, True, 9, 19, 1),
        ({'window_size': 10}, False, None, None, None),
        ({'window_size': 10, 'step_size': 5}, True, 4, 14, 3),
        ({'window_size': 10, 'step_size': 5}, False, None, None, 2),
        ({'window_size': 10, 'step_size': 20}, True, 19, 29, 1),
        ({'window_size': 10, 'step_size': 20}, False, None, None, None),
        ({'window_size': 6, 'step_size': 5}, True, 4, 10, 2),
        ({'window_size': 1, 'step_size': 5}, True, None, None, None),
        ({'window_size': 1}, True, None, None, None),
    ])
    def test_a_call_with_windows_that_move_warns(self, settings, moving, shift, reach, named):
        """Windows of one sample that start 5 samples apart move by up to 4 samples, so none reaches the next one."""
        x, y = _signals(rows=3000)
        _, messages = _messages(lambda: nmi.mi(
            x, y, split=nmi.Split(split_method='random'), model=nmi.Model(**SMALL),
            training=nmi.Training(max_epochs=1, use_random_window_offset=moving), **settings, **QUIET))
        said = [message for message in messages if message.startswith(self.LEAK)]
        assert len(said) == (0 if named is None else 1)
        if said:
            assert self._named(said[0]) == named
            assert (self.MOVES.format(shift=shift, reach=reach) in said[0]) == (reach is not None)

    @pytest.mark.parametrize('call, shift, reach, named', [
        (lambda x, y, trains, **kw: nmi.mi(trains, trains, window_size=1.0, **kw), 1, 2, 1),
        (lambda x, y, trains, **kw: nmi.mi(nmi.Continuous(x, sample_rate=10), nmi.Continuous(y, sample_rate=10),
                                           window_size=0.6, step_size=0.5, **kw), 0.4, 1, 2),
        (lambda x, y, trains, **kw: nmi.transfer_entropy(source=x, target=y, history_window=5, stride=5, **kw),
         4, 10, 2),
    ], ids=['spike times', 'a sample rate', 'rows that a stride thins'])
    def test_the_warning_gives_the_largest_move_in_the_unit_of_the_rows(self, call, shift, reach, named):
        """Windows of spike times move by any time inside one step. A signal with 10 samples per s moves by up to 4 of
        its 5 samples in a step. The rows of a transfer entropy with a history of 5 steps cover 6 steps and move by up
        to 4 of the 5 steps of the stride."""
        rng = np.random.default_rng(1)
        x, y = _signals(rows=3000, channels=1)
        trains = nmi.Spikes([np.sort(rng.uniform(0, 300, 3000)) for _ in range(2)])
        _, messages = _messages(lambda: call(x, y, trains, split=nmi.Split(split_method='random'),
                                             model=nmi.Model(**SMALL), training=nmi.Training(max_epochs=1), **QUIET))
        said = [message for message in messages if message.startswith(self.LEAK)]
        assert said and all(self.MOVES.format(shift=shift, reach=reach) in message for message in said)
        assert {self._named(message) for message in said} == {named}

    def test_the_split_that_dimensionality_shares_reads_the_reach(self):
        from neural_mi.analysis.dimensionality import _get_or_create_shared_split
        settings = {'row_step': 10.0, 'row_span': 10.0, 'split_method': 'random'}
        moving = types.SimpleNamespace(largest_shift=9)
        _, messages = _messages(lambda: _get_or_create_shared_split(settings, 1000, shifter=moving))
        assert any(message.startswith(self.LEAK) and self.MOVES.format(shift=9, reach=19) in message
                   for message in messages)
        _, messages = _messages(lambda: _get_or_create_shared_split(settings, 1000))
        assert not any(message.startswith(self.LEAK) for message in messages)
