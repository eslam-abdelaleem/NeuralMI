"""One row plan per quantity (neural_mi/data/plan.py).

A quantity's rows (the window times, the windows kept, the fits to the data and
the shifts) come from one plan of every stream it reads. Each term of a
difference selects its streams from the plan, so every term reads the same
rows. These tests hold the claims the plan makes: one grid over every stream,
settings resolved once, fits made per stream and the same in every term, one
offset per epoch for every stream, one window and one step per grid, and
windows that lie inside the recording of every stream.
"""
import warnings
from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.data.plan import PAIR, Roles, RowPlan, resolve_stream
from neural_mi.analysis.estimate import pair_plan


def _spikes(rng, start, end=120.0, rate=5.0, n=3):
    return [np.sort(rng.uniform(start, end, rng.poisson(rate * (end - start)))) for _ in range(n)]


def _difference_plan(x, w, y, shift=True, **w_params):
    spike = {'window_size': 0.5}
    return RowPlan(OrderedDict(x=resolve_stream(x, None, 'spike', spike),
                               w=resolve_stream(w, None, 'spike', {**spike, **w_params}),
                               y=resolve_stream(y, None, 'spike', spike)), shift=shift)


class TestOneGridForEveryStream:

    def test_the_grid_starts_where_the_latest_stream_starts(self):
        rng = np.random.default_rng(0)
        x, y, w = _spikes(rng, 0.0), _spikes(rng, 0.0), _spikes(rng, 40.0)
        plan = _difference_plan(x, w, y)
        assert plan.rows()['origin'] == pytest.approx(min(s[0] for s in w))

    @pytest.mark.parametrize('shift', [False, True])
    def test_every_term_reads_the_same_rows(self, shift):
        rng = np.random.default_rng(1)
        x, y, w = _spikes(rng, 0.0), _spikes(rng, 0.0), _spikes(rng, 40.0)
        plan = _difference_plan(x, w, y, shift=shift)
        joint = plan.build(Roles(x=('x', 'w')))
        conditioning = plan.build(Roles(x=('w',)))
        alone = plan.build(Roles(x=('x',)))
        assert joint.identity == conditioning.identity == alone.identity
        assert len(joint) == len(conditioning) == len(alone) == len(plan)

    def test_a_silent_window_of_any_stream_drops_the_row_of_every_term(self):
        """drop_empty_windows, on by default, keeps a row only where every spike stream fired."""
        rng = np.random.default_rng(2)
        x, y = _spikes(rng, 0.0, rate=20.0), _spikes(rng, 0.0, rate=20.0)
        w = _spikes(rng, 0.0, rate=0.2)       # silent in most windows
        plan = _difference_plan(x, w, y, shift=False)
        spikes = np.sort(np.concatenate(w))
        for start in plan.rows()['times']:
            assert np.any((spikes >= start) & (spikes < start + 0.5))
        assert plan.rows()['retention'][2] < 0.5

    def test_the_terms_moved_rows_stay_together(self):
        """One offset per epoch moves every stream, in every term."""
        rng = np.random.default_rng(3)
        x, y, w = _spikes(rng, 0.0), _spikes(rng, 0.0), _spikes(rng, 0.0)
        plan = _difference_plan(x, w, y)
        joint = plan.build(Roles(x=('x', 'w')))
        conditioning = plan.build(Roles(x=('w',)))
        for seed in range(3):
            g1, g2 = torch.Generator(), torch.Generator()
            g1.manual_seed(seed)
            g2.manual_seed(seed)
            (_, w_joint), y_joint = joint.shifter.windows_at(joint.shifter.random_shift(g1))
            w_alone, y_alone = conditioning.shifter.windows_at(
                conditioning.shifter.random_shift(g2))
            assert torch.equal(w_joint, w_alone) and torch.equal(y_joint, y_alone)


class TestSettingsResolvedOnce:

    def test_a_task_reads_the_settings_that_the_call_resolved(self):
        """The call resolves every stream once (data.plan.resolve_streams), and a task reads the settings that the
        call recorded."""
        from neural_mi.data.plan import resolve_streams
        rng = np.random.default_rng(0)
        x, y = rng.standard_normal((2000, 2)), rng.integers(0, 3, (2000, 1))
        window = {'window_size': 0.2, 'sample_rate': 100.0}
        streams = resolve_streams(OrderedDict(x=(x, None, 'continuous', window), y=(y, None, 'categorical', window)))
        assert streams['y'].params['sample_rate'] == 100.0
        plan = pair_plan(streams['x'], streams['y'], {'use_random_window_offset': True})
        assert plan.streams['y'].params['sample_rate'] == 100.0
        assert plan.rows()['windows']['y'].shape[0] == len(plan)

    def test_every_setting_is_filled_from_the_schema(self):
        from neural_mi.defaults import PROCESSOR_DEFAULTS
        stream = resolve_stream([np.array([0.1, 0.4])], None, 'spike', {'window_size': 0.5})
        assert set(stream.params) == set(PROCESSOR_DEFAULTS['spike'])
        assert stream.params['drop_empty_windows'] is True and stream.params['window_size'] == 0.5

    def test_w_reads_with_its_own_settings(self, monkeypatch):
        """Interaction information reads W with W's settings, not X's."""
        seen = []
        real_init = RowPlan.__init__

        def spy(self, streams, **kwargs):
            seen.append(OrderedDict(streams))
            real_init(self, streams, **kwargs)
        monkeypatch.setattr(RowPlan, '__init__', spy)
        rng = np.random.default_rng(0)
        x, y = rng.standard_normal((600, 1)), rng.standard_normal((600, 1))
        w = rng.integers(0, 3, (600, 1))
        nmi.interaction_information(nmi.Continuous(x), nmi.Continuous(y),
                                    nmi.Categorical(w, encoding_method='probability'), window_size=10,
                                    estimator=nmi.Estimator('ksg'), show_progress=False)
        assert seen[0]['w'].params['encoding_method'] == 'probability'

class TestFitsPerStream:

    def test_the_bursty_exclusion_of_w_is_the_same_in_every_term(self):
        """Each stream is its own dataset, so W's bursty neurons are judged among W's alone, the same
        way in the joint term as in the conditioning term."""
        rng = np.random.default_rng(4)
        x, y = _spikes(rng, 0.0), _spikes(rng, 0.0)
        w = _spikes(rng, 0.0) + [np.sort(rng.uniform(0, 120, 40000))]   # one bursty neuron
        plan = _difference_plan(x, w, y, shift=False, drop_bursty_neurons=True)
        joint = plan.build(Roles(x=('x', 'w')))
        conditioning = plan.build(Roles(x=('w',)))
        assert joint.x_data[1].shape == conditioning.x_data.shape
        assert conditioning.x_data.shape[1] == 3      # the bursty neuron is left out
        assert torch.equal(joint.x_data[1], conditioning.x_data)


class TestMovingRows:

    def test_a_step_longer_than_the_window_moves_every_stream_together(self):
        rng = np.random.default_rng(5)
        x = np.cumsum(rng.standard_normal((6000, 1)), axis=0)
        plan = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', {'window_size': 10, 'step_size': 30}),
                                   y=resolve_stream(x.copy(), None, 'continuous', {})), shift=True)
        dataset = plan.build(PAIR)
        for shift in (0, 11, 29):
            xs, ys = dataset.shifter.windows_at(shift)
            assert torch.equal(xs, ys)

    def test_a_row_whose_moved_window_fails_keeps_its_unmoved_windows(self):
        """On the grid in time a row that would fall silent at the drawn offset keeps its windows at
        offset 0 in every stream, so a silent window never reaches training."""
        # One spike 0.1 s into each second: the kept rows are the windows that open on it, and every
        # offset within one step moves them onto silence.
        x = [np.array([float(t) + 0.1 for t in range(100)])]
        plan = RowPlan(OrderedDict(x=resolve_stream(x, None, 'spike', {'window_size': 0.5}),
                                   y=resolve_stream([x[0].copy()], None, 'spike', {})), shift=True)
        rows = plan.rows()
        moved = rows['shifter'].windows_at(0.4)
        assert torch.equal(moved['x'], rows['windows']['x'])


def _drop_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call()
    return [str(w.message) for w in caught if 'drop_empty_windows' in str(w.message)]


def _not_read(signal):
    return (f"Settings of nmi.Spikes() of the signal `{signal}` given but not used: drop_empty_windows. "
            f"drop_empty_windows leaves out the windows without a spike. A function over time keeps every bin of a "
            f"spike signal, because dropping a bin would put two distant bins next to each other and change what an "
            f"offset means. Remove it from the record.")


def test_drop_empty_windows_has_no_effect_on_rows_built_by_offset():
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, 100, 400))]
    caught = _drop_warnings(lambda: nmi.active_information_storage(
        nmi.Spikes(spikes, bin_size=0.1, drop_empty_windows=True), history_window=2,
        estimator=nmi.Estimator('ksg'), show_progress=False))
    assert caught == [_not_read('x')]


def test_a_quantity_over_time_says_nothing_about_drop_empty_windows_that_the_call_did_not_set():
    """The default of the setting is no request of the caller, so it gives no warning. The warning names the
    argument of the call that holds the record."""
    rng = np.random.default_rng(0)
    source, target = ([np.sort(rng.uniform(0, 100, 400))] for _ in range(2))
    gaussian = nmi.Estimator('gaussian')
    assert _drop_warnings(lambda: nmi.active_information_storage(
        nmi.Spikes(source, bin_size=0.1), history_window=2, estimator=gaussian, show_progress=False)) == []
    caught = _drop_warnings(lambda: nmi.transfer_entropy(
        source=nmi.Spikes(source, bin_size=0.1), target=nmi.Spikes(target, bin_size=0.1, drop_empty_windows=True),
        history_window=2, estimator=gaussian, show_progress=False))
    assert caught == [_not_read('target')]


@pytest.mark.parametrize('window, step', [(1, None), (5, 5), (7, 3), (7, None), (10, None)])
def test_every_route_cuts_the_same_windows_from_the_same_samples(window, step):
    """A window of a stream sampled on a regular clock lies within its samples, on every route: the
    plan's unfold and grid routes, create_dataset, and the one-step grid of a quantity defined by
    offsets. A one-sample window on the last sample is cut, and a window that would run past the last
    sample is not."""
    from neural_mi.data.offsets import one_step_series
    from neural_mi.data import create_dataset
    x = np.arange(1200, dtype='float32')[:, None]
    params = {'window_size': window} if step is None else {'window_size': window, 'step_size': step}
    stride = step or window
    expected = (1200 - window) // stride + 1
    unfold = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', params),
                                 y=resolve_stream(x, None, 'continuous', params)))
    built = create_dataset(x, x, **params)
    assert unfold.route == 'unfold' and len(unfold) == expected
    # create_dataset builds the rows of a default call. Such a call keeps one step at the end for the offset of the
    # windows.
    shifted = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', params),
                                  y=resolve_stream(x, None, 'continuous', params)), shift=True)
    n = len(built.stream('x').data)
    assert n == len(shifted) and n in (expected, expected - 1)
    np.testing.assert_array_equal(np.asarray(built.stream('x').data), np.asarray(unfold.rows()['windows']['x'][:n]))
    # Y's samples start 0.6 later: the grid route, on the stretch both cover.
    t = np.arange(1200.0)
    grid = RowPlan(OrderedDict(x=resolve_stream(x, t, 'continuous', params),
                               y=resolve_stream(x, t + 0.6, 'continuous', params)))
    assert grid.route == 'grid' and len(grid) == int((1200 - window - 0.6) // stride) + 1
    if window == 1:
        record = resolve_stream(x, None, 'continuous', {'window_size': 1})
        series, missing, _ = one_step_series(OrderedDict(x=record, y=record))
        assert len(series['x']) == 1200 and missing is None


@pytest.mark.parametrize('kind', ['float64', 'int64', 'float32'])
@pytest.mark.parametrize('late', [0.0, 0.6])
def test_a_tensor_of_any_type_gives_rows_of_32_bits_on_every_route(kind, late):
    """The rows of a continuous signal hold floats of 32 bits, as a tensor and as an array of the same values, when
    the plan cuts by sample number and when it reads a grid in time. A call on a tensor of 64 bits trains."""
    values = (np.random.default_rng(0).normal(size=(400, 2)) * 10).astype(kind)
    t = np.arange(400.0)
    rows = {}
    for form, data in (('array', values), ('tensor', torch.tensor(values))):
        for shift in (False, True):
            plan = RowPlan(OrderedDict(x=resolve_stream(data, t, 'continuous', {'window_size': 4}),
                                       y=resolve_stream(data, t + late, 'continuous', {'window_size': 4})),
                           shift=shift)
            assert plan.route == ('grid' if late else 'unfold')
            rows[form, shift] = plan.rows()['windows']['x']
            assert rows[form, shift].dtype == torch.float32
    for shift in (False, True):
        np.testing.assert_array_equal(rows['tensor', shift].numpy(), rows['array', shift].numpy())
    if kind == 'float64' and not late:
        x = torch.tensor(values)
        result = nmi.mi(x, x.clone(), window_size=4, training=nmi.Training(max_epochs=1), seed=0,
                        show_progress=False, device='cpu')
        assert result.estimate is not None


def _record(kind, data, time, params):
    """The record of a signal of the kind ``kind`` with the settings of ``params`` but the window, which the call
    takes."""
    from neural_mi.config import SIGNALS
    settings = {key: value for key, value in params.items() if key not in ('window_size', 'step_size', 'step_fraction')}
    if time is not None:
        settings['timestamps'] = time
    return SIGNALS[kind](data, **settings)


class TestAWindowContainsEverySampleStampedInsideIt:
    """0.5 s at 25 Hz spans 12.5 samples. Every route gives that window 13 samples."""

    @staticmethod
    def _plan(shift=False):
        x = np.random.default_rng(0).standard_normal((500, 2)).astype('float32')
        params = {'window_size': 0.5, 'sample_rate': 25}
        return x, params, RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', params),
                                              y=resolve_stream(x, None, 'continuous', params)), shift=shift)

    def test_the_unfold_route_and_create_dataset_cut_windows_of_13_samples(self):
        from neural_mi.data import create_dataset
        x, params, plan = self._plan()
        built = create_dataset(nmi.Continuous(x, sample_rate=params['sample_rate']),
                               nmi.Continuous(x, sample_rate=params['sample_rate']), window_size=params['window_size'])
        assert plan.route == 'unfold'
        windows = plan.rows()['windows']['x']
        assert windows.shape[-1] == 13 and built.stream('x').data.shape[-1] == 13
        assert len(plan) == 38
        for a, b in zip(windows[:-1], windows[1:]):
            assert not set(a[0].tolist()) & set(b[0].tolist())

    def test_run_reads_the_windows_that_create_dataset_builds(self, monkeypatch):
        """The call reads windows of 13 samples, as create_dataset builds them."""
        widths = []
        rows = RowPlan.rows

        def spy(plan):
            built = rows(plan)
            widths.append(built['windows']['x'].shape[-1])
            return built
        monkeypatch.setattr(RowPlan, 'rows', spy)
        x, params, _ = self._plan()
        signal = nmi.Continuous(x, sample_rate=params['sample_rate'])
        nmi.mi(signal, signal, window_size=params['window_size'], estimator=nmi.Estimator('ksg'),
               show_progress=False)
        assert widths and set(widths) == {13}

    def test_the_unfold_route_says_how_many_samples_a_window_takes(self):
        """One warning names both signals, because both read the window alike."""
        _, _, plan = self._plan()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            plan.rows()
        assert [str(w.message) for w in caught] == [
            "In samples of the signals `x` and `y`, window_size=0.5 is 12.5. Each window takes 13 samples. The "
            "windows step by 13 samples."]

    def test_the_grid_route_cuts_windows_of_13_samples_and_says_so(self):
        """Two rates put the plan on the grid in time. The 25 Hz stream takes 13 samples in a window, and the
        step stays a duration."""
        plan = _grid_plan(OrderedDict(x=_sampled(25), y=_sampled(100)), window=0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            windows = plan.rows()['windows']
        said = [str(w.message) for w in caught]
        assert plan.route == 'grid'
        assert windows['x'].shape[-1] == 13 and windows['y'].shape[-1] == 50
        assert len(said) == 1 and said[0].startswith(
            "In samples of the signal `x`, window_size=0.5 is 12.5. Each window takes 13 samples. The windows start "
            "0.5 apart in time.")

    @pytest.mark.parametrize('shift', [False, True])
    def test_a_chunk_of_k_rows_has_k_rows(self, shift):
        _, _, plan = self._plan(shift)
        for lo, hi in [(0, 10), (5, 20), (3, 12)]:
            chunk = plan.cut(np.arange(lo, hi))
            assert len(chunk) == hi - lo
            assert chunk.rows()['windows']['x'].shape[-1] == 13
            np.testing.assert_array_equal(chunk.rows()['windows']['x'].numpy(),
                                          plan.rows()['windows']['x'][lo:hi].numpy())
            if shift:
                assert chunk.rows()['shifter'].n_windows >= hi - lo

    @pytest.mark.parametrize('window, step', [(0.3, 0.1), (0.5, 0.25), (0.62, 0.3)])
    def test_a_chunk_keeps_its_rows_when_the_step_is_not_whole_samples(self, window, step):
        x = np.random.default_rng(0).standard_normal((500, 2)).astype('float32')
        params = {'window_size': window, 'step_size': step, 'sample_rate': 25}
        plan = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', params),
                                   y=resolve_stream(x, None, 'continuous', params)), shift=True)
        for lo, hi in [(0, 5), (3, 9), (len(plan) - 6, len(plan))]:
            chunk = plan.cut(np.arange(lo, hi))
            assert len(chunk) == hi - lo
            assert chunk.rows()['shifter'].n_windows >= hi - lo


def _sampled(rate, seconds=40.0, start=0.0, clock=False, stamp=False):
    """A continuous stream as ``(data, time, settings)``. With ``clock`` it has time stamps, and
    otherwise a ``sample_rate``. With ``stamp`` each sample is its own time, so a window shows where it
    starts."""
    t = start + np.arange(int(seconds * rate)) / rate
    data = t[:, None] if stamp else np.stack([np.sin(3.1 * t), np.cos(1.7 * t)], 1)
    return data, (t if clock else None), ({} if clock else {'sample_rate': rate})


def _grid_plan(streams, window, step=None, shift=False):
    out = OrderedDict()
    for name, (data, time, settings) in streams.items():
        kind = settings.pop('kind', 'continuous') if 'kind' in settings else 'continuous'
        params = dict(settings, window_size=window)
        if step is not None:
            params['step_size'] = step
        out[name] = resolve_stream(data, time, kind, params)
    return RowPlan(out, shift=shift)


class TestStreamsStepTogether:
    """Rows cut by sample number step by a whole number of each stream's own samples. Streams whose
    steps differ in time would move apart row by row, so such a plan goes on the grid in time."""

    def test_a_step_that_is_whole_in_every_stream_is_cut_by_sample_number(self):
        plan = _grid_plan(OrderedDict(x=_sampled(30, stamp=True), y=_sampled(100, stamp=True)), window=0.5)
        windows = plan.rows()['windows']
        assert plan.route == 'unfold'
        np.testing.assert_allclose(windows['x'][:, 0, 0].numpy(), windows['y'][:, 0, 0].numpy(), atol=1e-6)

    @pytest.mark.parametrize('rates, window, step', [((30, 100), 0.25, None), ((25, 100), 0.5, None),
                                                     ((25, 100), 1.0, 0.5), ((100, 30), 0.25, None)])
    def test_row_i_starts_within_half_a_sample_of_its_time_in_every_stream(self, rates, window, step):
        """0.25 s is 7.5 samples at 30 Hz and 25 samples at 100 Hz. Cut by sample number, the first
        stream would step by 8 samples (0.267 s) and the second by 0.25 s. On the grid in time, row i of
        every stream starts at the recorded sample nearest to the start of the row."""
        plan = _grid_plan(OrderedDict(x=_sampled(rates[0], stamp=True), y=_sampled(rates[1], stamp=True)),
                        window=window, step=step)
        rows = plan.rows()
        assert plan.route == 'grid'
        assert len(plan) > 50
        for name, rate in zip(('x', 'y'), rates):
            first = rows['windows'][name][:, 0, 0].numpy().astype(float)
            assert np.all(np.abs(first - rows['times']) <= 0.5 / rate + 1e-5)
            np.testing.assert_allclose(first * rate, np.round(first * rate), atol=1e-2)

    def test_clocks_that_differ_by_less_than_half_a_sample_over_the_plan_stay_on_sample_numbers(self):
        """Two measured clocks never agree to the last digit. The plan is cut by sample number while
        the streams stay within half a sample of each other from the first row to the last."""
        t = np.arange(1000) / 25.0
        slower = t * (1 + 1e-7)
        x = np.sin(t)[:, None]
        plan = RowPlan(OrderedDict(x=resolve_stream(x, t, 'continuous', {'window_size': 0.48}),
                                   y=resolve_stream(x, slower, 'continuous', {'window_size': 0.48})))
        assert plan.route == 'unfold'


class TestCreateDatasetReturnsTheRowsOfRun:
    """create_dataset builds the row plan that the call trains on, so both read the same rows: for regular streams
    that start together (cut by sample number), for a stream that starts late and for a spike stream (both on
    one grid in time)."""

    CASES = {
        'regular streams that start together': lambda: (OrderedDict(x=_sampled(25), y=_sampled(25)), 'unfold'),
        'a stream that starts late': lambda: (OrderedDict(x=_sampled(25, clock=True),
                                                          y=_sampled(25, start=5.013, clock=True)), 'grid'),
        'a spike stream': lambda: (OrderedDict(x=TestAChunkContainsTheRowsOfItsParent._spike_stream(0),
                                               y=_sampled(25)), 'grid'),
    }

    @staticmethod
    def _arguments(streams):
        """The kind, the data, the clock and the settings of each stream, with a window of 0.5."""
        out = {}
        for name, (data, time, settings) in streams.items():
            settings = dict(settings)
            out[name] = (settings.pop('kind', 'continuous'), data, time, dict(settings, window_size=0.5))
        return out

    @pytest.mark.parametrize('case', sorted(CASES))
    @pytest.mark.parametrize('shift', [False, True])
    def test_create_dataset_and_run_read_the_same_rows(self, case, shift, monkeypatch):
        from neural_mi.data import create_dataset
        streams, route = self.CASES[case]()
        args = self._arguments(streams)
        (kind_x, x, time_x, params_x), (kind_y, y, time_y, params_y) = args['x'], args['y']
        window = {key: params_x[key] for key in ('window_size', 'step_size', 'step_fraction') if key in params_x}
        created = create_dataset(_record(kind_x, x, time_x, params_x), _record(kind_y, y, time_y, params_y), **window)
        assert created.plan.route == route
        seen = []
        rows = RowPlan.rows

        def spy(plan):
            built = rows(plan)
            seen.append(built)
            return built
        monkeypatch.setattr(RowPlan, 'rows', spy)
        nmi.mi(_record(kind_x, x, time_x, params_x), _record(kind_y, y, time_y, params_y), **window,
               estimator=nmi.Estimator('ksg'), training=nmi.Training(use_random_window_offset=shift), show_progress=False)
        assert seen
        for built in seen:
            n = len(built['times'])
            # create_dataset builds the rows of a default call. Such a call keeps one step at the end of the recording
            # for the offsets. A call without the offset can read one window more.
            assert n == len(created) or (not shift and n == len(created) + 1)
            m = min(n, len(created))
            for name in ('x', 'y'):
                np.testing.assert_allclose(built['windows'][name].numpy()[:m],
                                           created.stream(name).data[:m].numpy(), atol=1e-6)


class TestAChunkContainsTheRowsOfItsParent:
    """The rigorous ladder cuts a plan into the plans of its chunks (``RowPlan.cut``). A chunk has the
    rows at its indices: their count, their values at every shift, and the route that built them."""

    @staticmethod
    def _spike_stream(seed):
        rng = np.random.default_rng(seed)
        return ([np.sort(rng.uniform(0.0, 40.0, 800)) for _ in range(3)], None,
                {'kind': 'spike', 'bin_size': 0.1})

    CASES = {
        'one rate': lambda self: (OrderedDict(x=_sampled(25), y=_sampled(25)), 0.5, None),
        'one rate, a step of one sample': lambda self: (OrderedDict(x=_sampled(25), y=_sampled(25)), 0.3, 0.1),
        'two rates': lambda self: (OrderedDict(x=_sampled(25), y=_sampled(100)), 1.0, None),
        'two rates, a step below the window': lambda self: (OrderedDict(x=_sampled(25), y=_sampled(100)), 1.0, 0.2),
        'two rates on the grid': lambda self: (OrderedDict(x=_sampled(25), y=_sampled(100)), 0.5, None),
        'two rates with clocks': lambda self: (OrderedDict(x=_sampled(30, clock=True),
                                                           y=_sampled(100, clock=True)), 0.5, None),
        'clocks that start apart': lambda self: (OrderedDict(x=_sampled(25, clock=True),
                                                             y=_sampled(25, start=5.013, clock=True)), 0.48, None),
        'spikes and a continuous stream': lambda self: (OrderedDict(x=self._spike_stream(0), y=_sampled(25)),
                                                        0.5, None),
    }
    ROUTES = {'one rate': 'unfold', 'one rate, a step of one sample': 'unfold', 'two rates': 'unfold',
              'two rates, a step below the window': 'unfold', 'two rates on the grid': 'grid',
              'two rates with clocks': 'unfold', 'clocks that start apart': 'grid',
              'spikes and a continuous stream': 'grid'}

    @pytest.mark.parametrize('case', sorted(CASES))
    @pytest.mark.parametrize('shift', [False, True])
    def test_a_chunk_has_the_rows_of_its_parent(self, case, shift):
        streams, window, step = self.CASES[case](self)
        plan = _grid_plan(streams, window, step, shift=shift)
        assert plan.route == self.ROUTES[case]
        whole, n = plan.rows(), len(plan)
        for lo, hi in [(0, 5), (3, 9), (n - 6, n), (n // 2, n // 2 + 1), (0, n)]:
            chunk = plan.cut(np.arange(lo, hi))
            rows = chunk.rows()
            assert chunk.route == plan.route
            assert len(chunk) == hi - lo
            for name, built in rows['windows'].items():
                np.testing.assert_allclose(built.numpy(), whole['windows'][name][lo:hi].numpy(), atol=1e-6)
            if not shift:
                continue
            # The largest shift a plan cut by sample number draws, and most of a step on the grid.
            largest = (whole['shifter'].shifters[whole['shifter'].reference].max_shift
                       if plan.route == 'unfold' else 0.9 * plan.step)
            moved, moved_whole = rows['shifter'].windows_at(largest), whole['shifter'].windows_at(largest)
            for name, built in moved.items():
                np.testing.assert_allclose(built.numpy(), moved_whole[name][lo:hi].numpy(), atol=1e-6)

    @staticmethod
    def _chunks_hold_the_rows_of_the_whole(plan, name, size, every):
        """Every chunk of ``size`` rows, one every ``every`` rows, holds the rows of the whole plan."""
        whole = plan.rows()['windows'][name].numpy()
        for lo in range(0, len(whole) - size, every):
            np.testing.assert_array_equal(plan.cut(np.arange(lo, lo + size)).rows()['windows'][name].numpy(),
                                          whole[lo:lo + size])

    @pytest.mark.parametrize('binned', [True, False])
    @pytest.mark.parametrize('window', [0.02, 0.05])
    def test_a_chunk_keeps_a_spike_a_rounding_error_before_its_first_window(self, binned, window):
        # One spike lies one float number before the start of every window. It lies on the start up to rounding, so
        # the window that starts there counts it. Another spike lies 4 ms after every sample of the clock.
        t = np.arange(3000) * 0.01
        clock = nmi.Continuous(np.arange(3000, dtype=float)[:, None], timestamps=t)
        spikes = (lambda times: nmi.Spikes([times], bin_size=0.01)) if binned else (lambda times: nmi.Spikes([times]))
        starts = np.asarray(nmi.data.create_dataset(spikes(t + 0.004), clock, window_size=window).plan.rows()['times'])
        times = np.sort(np.concatenate([np.nextafter(starts[1:], -np.inf), t + 0.004]))
        self._chunks_hold_the_rows_of_the_whole(nmi.data.create_dataset(spikes(times), clock, window_size=window).plan,
                                                'x', 50, 37)

    @pytest.mark.parametrize('binned', [True, False])
    def test_a_chunk_of_trains_that_are_not_sorted_holds_the_rows_of_the_whole(self, binned):
        # The readers of spike times sort a train that is not sorted. The cut of a plan searches the same order, so
        # a chunk holds the spikes that the whole plan holds in its rows.
        rng = np.random.default_rng(0)
        trains = [rng.permutation(train) for train in _spikes(rng, 0.0, end=100.0)]
        spikes = (lambda times: nmi.Spikes(times, bin_size=0.1)) if binned else nmi.Spikes
        plan = nmi.data.create_dataset(spikes(trains), spikes(trains), window_size=1.0).plan
        in_order = nmi.data.create_dataset(spikes([np.sort(train) for train in trains]),
                                           spikes([np.sort(train) for train in trains]), window_size=1.0).plan
        np.testing.assert_array_equal(plan.rows()['windows']['x'].numpy(), in_order.rows()['windows']['x'].numpy())
        self._chunks_hold_the_rows_of_the_whole(plan, 'x', 40, 13)

    @staticmethod
    def _late(kind, late, window, n=6000):
        """The plan of X beside a second signal ``late`` periods after it. Both clocks jitter by 5 % of a period. At
        0.44 periods late a start lies just over 0.55 periods after the sample before it. A start that far from that
        sample stops reading it. A line fitted to the stamps of a chunk differs from the line of the whole recording,
        so it would move some starts across."""
        t = np.arange(n) * 0.01
        rng = np.random.default_rng(2)
        x_stamps, y_stamps = t + rng.normal(0, 0.0005, n), t + late * 0.01 + rng.normal(0, 0.0005, n)
        x = nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=x_stamps)
        # Seven labels, so that every chunk holds every label and has the width of the whole plan.
        y = (nmi.Categorical(np.arange(n) % 7, timestamps=y_stamps, encoding_method='full_trajectory')
             if kind == 'labels' else nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=y_stamps))
        return nmi.data.create_dataset(x, y, window_size=window).plan

    @pytest.mark.parametrize('window', [0.01, 0.05])
    @pytest.mark.parametrize('late', [0.3, 0.44, 0.48])
    @pytest.mark.parametrize('kind', ['labels', 'continuous'])
    def test_a_chunk_reads_its_samples_on_the_clock_of_the_whole_plan(self, kind, late, window):
        self._chunks_hold_the_rows_of_the_whole(self._late(kind, late, window), 'y', 40, 53)

    @pytest.mark.parametrize('kind', ['labels', 'continuous'])
    def test_a_chunk_of_a_plan_cut_before_reads_its_samples_on_the_clock_of_the_whole_plan(self, kind):
        # A call that keeps fewer rows than its plan holds (equalize_rows) cuts the plan before the ladder cuts it.
        plan = self._late(kind, 0.44, 0.01)
        whole, first = plan.rows()['windows']['y'].numpy(), plan.cut(np.arange(4000))
        for lo in range(0, 3900, 53):
            np.testing.assert_array_equal(first.cut(np.arange(lo, lo + 40)).rows()['windows']['y'].numpy(),
                                          whole[lo:lo + 40])

    @pytest.mark.parametrize('kind', ['labels', 'continuous'])
    def test_the_moved_rows_of_a_chunk_are_the_moved_rows_of_the_whole_plan(self, kind):
        # A window of 5 samples, so that the plan moves its rows by whole samples of both clocks.
        moving = RowPlan(self._late(kind, 0.44, 0.05).streams, shift=True)
        assert moving.shift and len(moving.offsets()) == 5
        for offset in moving.offsets()[:3]:
            moved = moving.rows()['shifter'].windows_at(offset)['y'].numpy()
            for lo in range(0, len(moved) - 40, 53):
                chunk = moving.cut(np.arange(lo, lo + 40)).rows()['shifter'].windows_at(offset)['y'].numpy()
                np.testing.assert_array_equal(chunk, moved[lo:lo + 40])

    @staticmethod
    def _at_their_time_stamps():
        """The plan of X beside 666 labels of three classes at random times, about one every 0.3 s, read at their
        time stamps under 'full_trajectory'. A slot is one label period long. A chunk measures no period of its own,
        so its slots are the slots of the whole plan."""
        t = np.arange(20000) / 100.0 + np.random.default_rng(3).normal(0, 0.0002, 20000)
        stamps = np.sort(np.random.default_rng(9).uniform(0, 200.0, 666))
        x = nmi.Continuous(np.arange(20000, dtype=float)[:, None], timestamps=t)
        y = nmi.Categorical(np.random.default_rng(5).integers(0, 3, 666), timestamps=stamps,
                            encoding_method='full_trajectory', reading_method='timestamps')
        return nmi.data.create_dataset(x, y, window_size=0.5).plan

    def test_a_chunk_of_labels_read_at_their_time_stamps_holds_the_rows_of_the_whole_plan(self):
        self._chunks_hold_the_rows_of_the_whole(self._at_their_time_stamps(), 'y', 40, 23)

    def test_the_moved_rows_of_labels_read_at_their_time_stamps_hold_the_labels_stamped_inside_them(self):
        plan = self._at_their_time_stamps()
        moving, stamps = RowPlan(plan.streams, shift=True), np.asarray(plan.streams['y'].time)
        starts = np.asarray(moving.rows()['times'])
        for offset in (0.0, 0.13, 0.37):
            moved = moving.rows()['shifter'].windows_at(offset)['y'].numpy()[:, 0, :].reshape(len(starts), -1, 3)
            for row, start in zip(moved, starts):
                inside = (stamps >= start + offset) & (stamps < start + offset + 0.5)
                assert row.sum() == inside.sum() or inside.sum() == 0
            for lo in range(0, len(starts) - 40, 53):
                chunk = moving.cut(np.arange(lo, lo + 40)).rows()['shifter'].windows_at(offset)['y'].numpy()
                np.testing.assert_array_equal(chunk[:, 0, :].reshape(40, -1, 3), moved[lo:lo + 40])


@pytest.mark.parametrize('kind', ['integer labels', 'integer labels with gaps', 'float labels', 'spike times'])
def test_a_chunk_has_the_width_of_the_whole_plan(kind):
    """A chunk reads its rows with the width of the rows of the whole plan: the categories of a categorical signal
    and the slots of a spike signal. The first chunks hold one label, or few spikes, and keep that width."""
    rng = np.random.default_rng(0)
    n = 3000
    if kind == 'spike times':
        x = nmi.Spikes([np.sort(np.r_[rng.uniform(0, 30, 600), rng.uniform(20, 21, 300)]),
                        np.sort(rng.uniform(0, 30, 900))], duration=30.0)
        y, window, every = nmi.Continuous(rng.normal(size=(n, 1)), sample_rate=100.0), 0.2, 18
    else:
        labels = rng.integers(0, 3, size=n)
        labels[:600] = 2
        names = {'integer labels': [0, 1, 2], 'integer labels with gaps': [-3, 5, 9], 'float labels': [0, 0.5, 1]}
        x = nmi.Categorical(np.array(names[kind])[labels[:, None]])
        y, window, every = nmi.Continuous(rng.normal(size=(n, 1))), 5, 74
    plan = nmi.data.create_dataset(x, y, window_size=window).plan
    TestAChunkContainsTheRowsOfItsParent._chunks_hold_the_rows_of_the_whole(plan, 'x', 50, every)


@pytest.mark.parametrize('bin_size', [0.01, 0.001])
def test_a_spike_on_the_edge_of_a_bin_counts_there_in_unix_time(bin_size):
    """One spike on the first edge of every bin, beside a continuous signal on the same clock, with time stamps
    that start at 1.7e9 s. Two float numbers lie 2.4e-7 s apart there, more than a millionth of a bin, so a spike
    is compared with a few such steps as well (data.grid.edge_tolerance)."""
    n, origin = 3000, 1.7e9
    stamps = origin + np.arange(n) * 0.01
    spikes = origin + np.arange(int(round(n * 0.01 / bin_size))) * bin_size
    for n_bins in (2, 6):
        rows = nmi.data.create_dataset(nmi.Spikes([spikes], bin_size=bin_size),
                                       nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=stamps),
                                       window_size=n_bins * bin_size)
        counts = np.rint(np.asarray(rows.stream('x').data)[:, 0, :]).astype(int)
        assert (counts == 1).all()


def test_the_starts_of_a_grid_do_not_drift_in_unix_time():
    """Each start of the grid is origin + i * step, rounded once. A grid that adds a step rounded at 1.7e9 s
    drifts by 4.2e-8 s per window of 0.006 s."""
    n, origin = 3000, 1.7e9
    stamps = origin + np.arange(n) * 0.01
    plan = nmi.data.create_dataset(nmi.Spikes([origin + np.arange(30000) * 0.001], bin_size=0.001),
                                   nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=stamps),
                                   window_size=0.006).plan
    times = np.asarray(plan.rows()['times'])
    index = np.rint((times - origin) / plan.step)
    np.testing.assert_array_equal(times, origin + index * plan.step)


@pytest.mark.parametrize('binned', [False, True])
def test_a_chunk_reads_a_spike_on_an_edge_as_its_whole_plan_across_a_power_of_two(binned):
    """The tolerance of an edge depends on the time of the edge. Time stamps that cross 2**30 s change the step
    between two float numbers, so a chunk below the power reads with the tolerance of the whole plan as well."""
    origin = 2.0 ** 30 - 5.0
    t = origin + np.arange(1000) / 100.0
    clock = nmi.Continuous(np.arange(1000, dtype=float)[:, None], timestamps=t)
    starts = np.asarray(nmi.data.create_dataset(nmi.Spikes([t + 0.004]), clock, window_size=0.02,
                                                step_size=0.01).plan.rows()['times'])
    spikes = np.sort(np.r_[starts[1:] - 7e-7, t + 0.004])
    x = nmi.Spikes([spikes], bin_size=0.01) if binned else nmi.Spikes([spikes])
    plan = nmi.data.create_dataset(x, clock, window_size=0.02, step_size=0.01).plan
    TestAChunkContainsTheRowsOfItsParent._chunks_hold_the_rows_of_the_whole(plan, 'x', 50, 10)


class TestEveryWindowLiesInsideTheRecording:
    """``reference/USING.md`` says "A window is kept only where every signal has data". Samples and labels end one
    period after their last sample. Spikes end at ``duration``, or at the last spike without it."""

    T = np.arange(100) / 10
    TRAINS = [np.r_[0.0, np.sort(np.random.default_rng(seed).uniform(0.1, 9.6, 80)), 9.7] for seed in (0, 1)]
    RECORDINGS = {
        'samples': (np.random.default_rng(2).normal(size=(100, 2)), T, 'continuous', {}),
        'labels': (np.random.default_rng(3).integers(0, 3, (100, 1)), T, 'categorical', {}),
        'spike times': (TRAINS, None, 'spike', {'duration': 10.0}),
        'spikes in bins': (TRAINS, None, 'spike', {'duration': 10.0, 'bin_size': 0.5}),
        'spike times without a duration': (TRAINS, None, 'spike', {}),
        'spikes in bins without a duration': (TRAINS, None, 'spike', {'bin_size': 0.5}),
    }

    @staticmethod
    def _starts(end, window, step, moves):
        """The starts of the windows from 0 on that end by ``end``. Windows that move keep one step free there."""
        last = end - window - (step if moves else 0.0)
        return [step * i for i in range(1000) if step * i <= last + 1e-9]

    def _plan(self, names, window, step, moves, lag=0.0):
        streams = OrderedDict()
        for name, recording in zip('xy', names):
            data, time, kind, settings = self.RECORDINGS[recording]
            streams[name] = resolve_stream(data, time, kind, {'window_size': window, 'step_size': step, **settings})
        if lag:
            streams['y'] = replace(streams['y'], lag=lag)
        return RowPlan(streams, shift=moves)

    @pytest.mark.parametrize('moves', [True, False], ids=['windows that move', 'windows that stay'])
    @pytest.mark.parametrize('window, step', [(3.0, 1.0), (3.0, 3.0), (2.5, 2.5), (1.0, 1.0), (1.0, 0.5)])
    @pytest.mark.parametrize('recording', RECORDINGS)
    def test_the_windows_of_a_recording_from_0_to_10(self, recording, window, step, moves):
        end = 9.7 if 'without' in recording else 10.0
        times = self._plan([recording], window, step, moves).rows()['times']
        np.testing.assert_allclose(times, self._starts(end, window, step, moves), atol=1e-9)

    @pytest.mark.parametrize('lag', [0.0, 2.0, -2.0])
    @pytest.mark.parametrize('first, second', [('spike times without a duration', 'samples'),
                                               ('labels', 'spikes in bins'),
                                               ('spike times', 'spike times without a duration')])
    def test_the_windows_of_two_signals_end_by_the_end_of_each(self, first, second, lag):
        """A lag moves the windows of the second signal. They lie inside this signal as well."""
        window, step = 1.0, 0.5
        times = self._plan([first, second], window, step, False, lag).rows()['times']
        ends = [9.7 if 'without' in name else 10.0 for name in (first, second)]
        starts = self._starts(min(ends[0], ends[1] - lag), window, step, False)
        expected = [start for start in starts if start + lag >= 0]
        np.testing.assert_allclose(times, expected, atol=1e-9)

    def test_a_function_over_time_reads_the_bins_that_lie_inside_the_recording(self):
        """The last spike at 9.7 lies in the bin from 9.5 to 10. The recording ends with this spike unless ``duration``
        says that it goes on."""
        for duration, bins in ((None, 19), (10.0, 20)):
            signal = nmi.Spikes(self.TRAINS, bin_size=0.5, duration=duration, drop_empty_windows=False)
            rows = nmi.data.create_dataset(signal, window_size=0.5, keep_every_window=True)
            assert len(rows) == bins

    def test_a_recording_shorter_than_its_window_stops_the_call(self):
        with pytest.raises(nmi.InsufficientDataError, match=r"The signals hold no window of 12 .* is shorter than one "
                                                            r"window"):
            self._plan(['spike times'], 12.0, 12.0, False).rows()


class TestARecordingThatMovesInTime:
    """A recording whose signals all move by one time gives the rows, the counts and the numbers of the unmoved
    recording. The first two moves put every time below 0, the third puts some of them there and the last one moves the
    recording to a later time. The first is a whole number of windows, of steps and of bins, the others are none.
    Every time is a multiple of 1/1024, so a move adds no rounding."""

    MOVES = (-128.0, -200.3125 - 1 / 1024, -37.3125 - 1 / 1024, 13.3125 + 1 / 1024)
    RNG = np.random.default_rng(3)
    CLOCK = np.arange(60 * 16) / 16
    POSITION = np.cumsum(RNG.normal(size=(60 * 16, 2)), axis=0)
    LABELS = RNG.integers(0, 3, size=(60 * 16, 1))
    TRAINS = np.sort(RNG.integers(0, 60 * 1024, size=(6, 200)), axis=1) / 1024
    X, W = list(TRAINS[:2]), list(TRAINS[2:4])
    Y = [np.sort(np.r_[x[::2] + 1 / 16, y[::4]]) for x, y in zip(X, TRAINS[4:])]
    NO_SPIKE = np.zeros(0)
    BINS = dict(bin_size=0.125)
    KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
    GAUSSIAN = dict(KSG, estimator=nmi.Estimator('gaussian'))
    NETWORK = dict(model=nmi.Model(hidden_dim=8, n_layers=1), device='cpu', seed=0, show_progress=False,
                   training=nmi.Training(max_epochs=2, batch_size=32))

    @classmethod
    def _spikes(cls, trains, move, duration=None, **settings):
        """The spike trains moved by ``move``. ``duration`` is the time at which the unmoved recording ends."""
        if duration is not None:
            settings['duration'] = duration + move
        return nmi.Spikes([train + move for train in trains], **settings)

    @classmethod
    def _samples(cls, move, **settings):
        return nmi.Continuous(cls.POSITION, timestamps=cls.CLOCK + move, **settings)

    @classmethod
    def _labels(cls, move, **settings):
        return nmi.Categorical(cls.LABELS, timestamps=cls.CLOCK + move, **settings)

    RECORDS = {'spike times': {}, 'counts': BINS, 'bins that do not fit the window': dict(bin_size=0.3),
               'a pad': dict(start_pad_fraction=0.25, padding_value=0.0), 'a cap': dict(max_spikes_per_window=2),
               'silent windows': dict(drop_empty_windows=False), 'an end after the last spike': dict(duration=70),
               'an end before the last spike': dict(duration=40, **BINS)}
    BESIDE = {'alone': None, 'beside spikes': lambda cls, move: cls._spikes(cls.W, move),
              'beside samples': lambda cls, move: cls._samples(move),
              'beside labels': lambda cls, move: cls._labels(move),
              'beside labels at their time stamps': lambda cls, move: cls._labels(move, reading_method='timestamps')}

    @pytest.mark.parametrize('beside', BESIDE)
    @pytest.mark.parametrize('record', RECORDS)
    def test_the_rows_and_the_counts(self, record, beside):
        """The rows, their starts from the start of the recording on, the stretch that the windows read and the
        numbers of the spikes and of the samples that no window reads."""
        def built(move):
            other = self.BESIDE[beside] and self.BESIDE[beside](type(self), move)
            return nmi.data.create_dataset(self._spikes(self.X, move, **self.RECORDS[record]), other, window_size=1.0,
                                           step_size=0.5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rows = built(0.0)
            unread = rows.plan.unread()
            for move in self.MOVES:
                moved = built(move)
                np.testing.assert_array_equal(moved.window_times - move, rows.window_times)
                assert moved.n_windows_built == rows.n_windows_built
                for name in rows.stream_names:
                    assert torch.equal(moved.stream(name).data, rows.stream(name).data)
                again = moved.plan.unread()
                assert again['streams'] == unread['streams']
                assert tuple(time - move for time in again['stretch']) == unread['stretch']

    @staticmethod
    def _permutation(shuffle_method):
        return nmi.Permutation(n_permutations=3, shuffle_method=shuffle_method, warn_permutations_below=1)

    CALLS = {
        'spike times': lambda c, t: nmi.mi(c._spikes(c.X, t), c._spikes(c.Y, t), window_size=1.0, **c.KSG),
        'counts': lambda c, t: nmi.mi(c._spikes(c.X, t, **c.BINS), c._spikes(c.Y, t, **c.BINS), window_size=1.0,
                                      **c.KSG),
        'beside samples': lambda c, t: nmi.mi(c._spikes(c.X, t, **c.BINS), c._samples(t), window_size=0.5, **c.KSG),
        'beside labels': lambda c, t: nmi.mi(c._spikes(c.X, t), c._labels(t), window_size=0.5, **c.KSG),
        'silent windows': lambda c, t: nmi.mi(c._spikes(c.X, t, drop_empty_windows=False, **c.BINS),
                                              c._spikes(c.Y, t, drop_empty_windows=False), window_size=0.5, **c.KSG),
        'an end after the last spike': lambda c, t: nmi.mi(
            c._spikes(c.X, t, 70, drop_empty_windows=False), c._spikes(c.Y, t, 70, drop_empty_windows=False),
            window_size=1.0, **c.KSG),
        'an end before the last spike': lambda c, t: nmi.mi(c._spikes(c.X, t, 40), c._spikes(c.Y, t, 40),
                                                            window_size=1.0, **c.KSG),
        'a pad': lambda c, t: nmi.mi(c._spikes(c.X, t, start_pad_fraction=0.25, padding_value=0.0),
                                     c._spikes(c.Y, t, start_pad_fraction=0.25), window_size=1.0, **c.KSG),
        'a later signal': lambda c, t: nmi.mi(c._spikes(c.X, t), c._spikes(c.Y, t), window_size=1.0, lag=0.25,
                                              **c.KSG),
        'a list of lags': lambda c, t: nmi.mi(c._spikes(c.X, t), c._samples(t), window_size=1.0, lag=[-1.5, 0, 1],
                                              **c.KSG),
        'pairs of two signals': lambda c, t: nmi.mi(c._spikes(c.X, t), c._spikes(c.Y, t), pairwise=True,
                                                    window_size=1.0, **c.KSG),
        'pairs of one recording': lambda c, t: nmi.mi(c._spikes(c.X, t), pairwise=True, lag=[0, 0.5], window_size=1.0,
                                                      **c.KSG),
        'a circular shift': lambda c, t: nmi.mi(c._spikes(c.X, t), c._spikes(c.Y, t), window_size=1.0,
                                                permutation=c._permutation('circular'), **c.KSG),
        'a block shuffle': lambda c, t: nmi.mi(c._spikes(c.X, t, 70), c._samples(t), window_size=1.0,
                                               permutation=c._permutation('block'), **c.KSG),
        'a grid of windows': lambda c, t: nmi.mi(c._spikes(c.X, t), c._spikes(c.Y, t),
                                                 sweep_grid={'window_size': [0.5, 1.0, 1.5]}, **c.KSG),
        'the rigorous correction': lambda c, t: nmi.mi(
            c._spikes(c.X, t), c._samples(t), window_size=0.5,
            rigorous=nmi.Rigorous(n_chunks=[1, 2, 3], min_fit_points=2), **c.KSG),
        'a third signal': lambda c, t: nmi.conditional_mi(
            c._spikes(c.X, t, **c.BINS), c._spikes(c.Y, t, **c.BINS), given=c._spikes(c.W, t, **c.BINS),
            window_size=0.25, **c.GAUSSIAN),
        'transfer entropy': lambda c, t: nmi.transfer_entropy(
            source=c._spikes(c.X, t, **c.BINS), target=c._spikes(c.Y, t, **c.BINS), history_window=2, lag=[0, 1],
            **c.GAUSSIAN),
        'transfer entropy to samples': lambda c, t: nmi.transfer_entropy(
            source=c._spikes(c.X, t, bin_size=1 / 16), target=c._samples(t), history_window=2, both_directions=True,
            permutation=c._permutation('circular'), **c.GAUSSIAN),
        'a network with rows that move': lambda c, t: nmi.mi(c._spikes(c.X, t), c._spikes(c.Y, t), window_size=0.5,
                                                             step_size=0.25, **c.NETWORK),
        'the precision of the spike times': lambda c, t: nmi.coding_precision(
            c._spikes(c.X, t), c._samples(t), window_size=0.5, corruption_levels=[0.0, 0.125], **c.NETWORK),
    }

    @staticmethod
    def _numbers(result):
        """Every number of the table of a result, of its repeats and of its null trials."""
        tables = [table.select_dtypes('number').to_numpy(dtype=float) for table in (result.dataframe, result.repeats)]
        assert np.isfinite(tables[0]).any()
        return [*tables, np.asarray(result.get('null_distribution', []), dtype=float)]

    @pytest.mark.parametrize('call', CALLS)
    def test_the_numbers_of_a_call(self, call):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            unmoved = self._numbers(self.CALLS[call](type(self), 0.0))
            for move in self.MOVES:
                for table, expected in zip(self._numbers(self.CALLS[call](type(self), move)), unmoved):
                    np.testing.assert_array_equal(table, expected)

    def _beside_a_silent_signal(self, move, first, lag):
        """The rows of a population without a spike and of samples that start at ``move``. The samples are the first
        signal or the second one, and the second one has the lag."""
        silent = resolve_stream([self.NO_SPIKE], None, 'spike',
                                dict(window_size=1.0, duration=60 + move, drop_empty_windows=False))
        samples = resolve_stream(self.POSITION, self.CLOCK + move, 'continuous', dict(window_size=1.0))
        x, y = (silent, samples) if first else (samples, silent)
        return RowPlan(OrderedDict(x=x, y=replace(y, lag=lag))).rows()

    @pytest.mark.parametrize('lag', [0, 1.0, -1.0, -1.3])
    @pytest.mark.parametrize('first', [False, True])
    def test_a_signal_without_a_spike_starts_with_a_signal_that_starts_before_0(self, first, lag):
        """Such a signal has no time of its own. The recording can end before 0, so a start at 0 would leave no row."""
        unmoved = self._beside_a_silent_signal(0.0, first, lag)
        assert len(unmoved['times']) == {0: 60, 1.0: 59, -1.0: 59, -1.3: 58}[lag]
        for move in self.MOVES[:3]:
            moved = self._beside_a_silent_signal(move, first, lag)
            np.testing.assert_array_equal(moved['times'] - move, unmoved['times'])
            assert all(torch.equal(moved['windows'][name], unmoved['windows'][name]) for name in 'xy')

    def test_a_signal_without_a_spike_starts_at_0_beside_a_signal_that_starts_later(self):
        """The silent signal has the 13.3 units of time before the first sample, so a lag of -1 finds its windows."""
        for lag, rows in ((0, 60), (1.0, 59), (-1.0, 60)):
            assert len(self._beside_a_silent_signal(self.MOVES[3], False, lag)['times']) == rows

    def test_two_neurons_without_a_spike_have_the_windows_of_the_whole_recording(self):
        """The pairs of a recording of 60 s with four neurons, two of which are silent. The windows of every pair start
        with the first spike of the recording. The pair of the two silent neurons has them as well. The time from this
        spike to 60 s has room for 59 windows of 1 s. The call keeps one step free at its end, so it has 58."""
        def windows(move):
            trains = [self.X[0], self.NO_SPIKE, self.X[1], self.NO_SPIKE]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pairs = nmi.mi(self._spikes(trains, move, 60, drop_empty_windows=False, **self.BINS), pairwise=True,
                               window_size=1.0, **self.KSG).repeats.set_index(['channel_x', 'channel_y'])
            return pairs['n_windows_built'], pairs['estimate_raw']
        built, unmoved = windows(0.0)
        for move in self.MOVES:
            counts, estimates = windows(move)
            assert counts.equals(built) and set(counts) == {58}
            np.testing.assert_array_equal(estimates, unmoved)

    def test_a_recording_before_a_stimulus_at_0(self):
        """One spike every half second from -3 s on. ``duration=0`` ends the recording at the stimulus, and the
        windows read the spikes before it."""
        trains = [np.arange(-6, 6) / 2]
        rows = nmi.data.create_dataset(nmi.Spikes(trains, bin_size=0.5, duration=0.0), window_size=1.0,
                                       keep_every_window=True)
        assert rows.window_times.tolist() == [-3.0, -2.0, -1.0] and torch.equal(rows.x_data, torch.ones(3, 1, 2))

    def test_a_recording_that_ends_before_its_first_spike_stops_with_the_two_times(self):
        with pytest.raises(nmi.InsufficientDataError, match=r"The latest of their starts is 0.5. The earliest of "
                                                            r"their ends is -2."):
            nmi.data.create_dataset(nmi.Spikes([np.array([0.5, 3.0])], duration=-2.0), window_size=1.0)
