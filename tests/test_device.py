# tests/test_device.py
"""The device a call trains on when it names none (neural_mi/analysis/runner.py).

The decision is tested with injected step times, so it does not depend on the
machine; one end-to-end call checks the timing path and the recorded device.
"""
import math

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.analysis import runner as dev
from neural_mi.analysis.task import Task, run_training_task
from neural_mi.defaults import base_settings
from neural_mi.analysis.estimate import pair_plan
from neural_mi.data.plan import PAIR, TermRows


def _tasks(n, n_epochs=100):
    return [Task(rows=None, settings={'n_epochs': n_epochs}) for _ in range(n)]


@pytest.fixture
def timings(monkeypatch):
    """Step times by device, as (seconds per step, steps per epoch). A device left out fails the test if timed."""
    monkeypatch.setattr(dev, 'accelerator', lambda: 'mps')
    times = {}

    def fake(task, device, threads):
        assert device in times, f"{device} was timed"
        return times[device]
    monkeypatch.setattr(dev, '_time', fake)
    return times


def test_a_named_device_is_kept(timings):
    tasks = [Task(rows=None, settings={'device': 'cpu', 'n_epochs': 100})]
    assert dev.with_device(tasks, 1) is tasks


def test_without_a_gpu_nothing_is_timed(timings, monkeypatch):
    monkeypatch.setattr(dev, 'accelerator', lambda: None)
    assert dev.choose_device(_tasks(1), 1) == 'cpu'


def test_a_worker_never_times(timings, monkeypatch):
    monkeypatch.setattr(dev.mp, 'parent_process', lambda: object())
    assert dev.choose_device(_tasks(1), 1) == 'cpu'


def test_a_short_call_does_not_time_the_gpu(timings):
    timings['cpu'] = (1e-3, 100)                    # 10 s of training in all
    assert dev.choose_device(_tasks(1), 1) == 'cpu'


def test_the_gpu_is_chosen_when_clearly_faster(timings):
    timings.update(cpu=(1e-2, 1000), mps=(2e-3, 1000))
    assert dev.choose_device(_tasks(1), 1) == 'mps'


def test_parallel_workers_need_the_gpu_to_beat_them_together(timings):
    # Five times faster than one worker, half as fast as ten.
    timings.update(cpu=(1e-2, 1000), mps=(2e-3, 1000))
    assert dev.choose_device(_tasks(10), 10) == 'cpu'


def test_a_small_gain_is_not_worth_the_gpu(timings):
    timings.update(cpu=(1e-2, 1000), mps=(1e-2 / 1.2, 1000))
    assert dev.choose_device(_tasks(1), 1) == 'cpu'


def test_timing_a_task_does_not_train_it():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1000, 3)).astype(np.float32)
    params = base_settings({'device': 'cpu', 'batch_size': 64})
    y = x + rng.standard_normal(x.shape).astype(np.float32)
    timed = run_training_task(Task(TermRows(pair_plan(x, y, params), PAIR), params, time_steps=True))
    assert set(timed) == {'seconds_per_step', 'steps_per_epoch'}
    assert timed['seconds_per_step'] > 0
    assert timed['steps_per_epoch'] == math.ceil(int(1000 * params['train_fraction']) / 64)


def test_a_call_that_names_no_device_records_the_one_it_used():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1000, 3))
    result = nmi.mi(x, x + rng.standard_normal(x.shape), training=nmi.Training(n_epochs=3), seed=0,
                    show_progress=False, verbose=False)
    assert result.runs['device'].tolist() == ['cpu']      # too short a call to time a GPU


def _device_spy(monkeypatch):
    """Pretend a GPU exists, record every choice of a device, and record the device each task trains on."""
    calls, seen = [], []
    monkeypatch.setattr(dev, 'accelerator', lambda: 'cuda')
    monkeypatch.setattr(dev, 'choose_device', lambda tasks, n_workers: calls.append(len(tasks)) or 'cpu')
    original = dev.run_training_task

    def spy(task):
        seen.append(task.settings.get('device'))
        return original(task)
    monkeypatch.setattr(dev, 'run_training_task', spy)
    return calls, seen


def _pair():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 4)).astype(np.float32)
    return x, x + rng.standard_normal(x.shape).astype(np.float32)


@pytest.mark.parametrize('mode, kwargs', [
    ('estimate', {}),
    ('lag', {'lag': nmi.Lag(lag_range=range(-1, 2))}),
    ('dimensionality', {}),
])
def test_every_mode_that_trains_asks_for_a_device(monkeypatch, mode, kwargs):
    calls, seen = _device_spy(monkeypatch)
    x, y = _pair()
    nmi.run(x, y, mode=mode, training=nmi.Training(n_epochs=2, batch_size=64), show_progress=False,
            verbose=False, **kwargs)
    assert calls, f"mode={mode} never consulted choose_device"
    assert seen and set(seen) == {'cpu'}


def _memory_warnings(mode='estimate', **run_kwargs):
    import warnings
    x, y = _pair()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.run(x[:300], y[:300], mode=mode, training=nmi.Training(n_epochs=1, batch_size=64, dataset_device='auto'),
                show_progress=False, verbose=False, **run_kwargs)
    return [w for w in caught if 'sequential tasks' in str(w.message)]


def test_a_lag_call_gives_the_memory_warning_a_sweep_gives():
    sweep = _memory_warnings(sweep_grid={'run_id': list(range(22))})
    lag = _memory_warnings(mode='lag', lag=nmi.Lag(lag_range=range(-11, 11)))
    assert len(sweep) == 1
    assert len(lag) == 1


@pytest.mark.parametrize('mode, kwargs', [
    ('conditional', {}),
    ('lag', {'lag': nmi.Lag(lag_range=range(-1, 2))}),
])
def test_a_call_chooses_its_device_once(monkeypatch, mode, kwargs):
    """A conditional call trains two terms, and a lag call trains one network for each lag. Each call times the
    device once and trains every network on the choice (one_call)."""
    calls, seen = _device_spy(monkeypatch)
    x, y = _pair()
    settings = dict(training=nmi.Training(n_epochs=2, batch_size=64), show_progress=False, verbose=False)
    if mode == 'conditional':
        nmi.conditional_mi(x, y, given=np.random.default_rng(1).standard_normal((400, 2)), **settings)
    else:
        nmi.run(x, y, mode=mode, **settings, **kwargs)
    assert len(calls) == 1
    assert len(seen) > 1 and set(seen) == {'cpu'}
