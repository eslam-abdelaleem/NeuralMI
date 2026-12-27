# tests/test_device.py
"""The device a call trains on when it names none (neural_mi/analysis/runner.py).

The decision is tested with injected step times, so it does not depend on the
machine; one end-to-end call checks the timing path and the recorded device.
"""
import math

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis import runner as dev
from neural_mi.analysis.task import Task, run_training_task
from neural_mi.defaults import base_settings
from neural_mi.devices import get_device
from tests.plan_factory import rows_of


def _tasks(n, max_epochs=100):
    return [Task(rows=None, settings={'max_epochs': max_epochs}) for _ in range(n)]


@pytest.fixture
def timings(monkeypatch):
    """Step times by device, as (seconds per step, steps per epoch). A device left out fails the test if timed."""
    monkeypatch.setattr(dev, 'accelerator', lambda: 'mps')
    times = {}

    def fake(task, device, threads, n_networks=1):
        assert device in times, f"{device} was timed"
        return times[device]
    monkeypatch.setattr(dev, '_time', fake)
    return times


def test_a_named_device_is_kept(timings):
    tasks = [Task(rows=None, settings={'device': 'cpu', 'max_epochs': 100})]
    assert dev.with_device(tasks, 1) is tasks


def test_without_a_gpu_nothing_is_timed(timings, monkeypatch):
    monkeypatch.setattr(dev, 'accelerator', lambda: None)
    assert dev.choose_device(_tasks(1), 1) == 'cpu'


def test_a_worker_never_times(timings, monkeypatch, caplog):
    from neural_mi import messages
    monkeypatch.setattr(messages, '_IN_WORKER', True)
    with caplog.at_level('INFO', logger='neural_mi'):
        assert dev.choose_device(_tasks(1), 1) == 'cpu'
    assert 'Training on' not in caplog.text         # the main process reports the device of the call


def test_a_process_that_the_user_started_chooses_its_device_as_the_main_process_does(timings, monkeypatch):
    """Only a worker started by n_workers trains on the CPU without a choice. A call in a process of the user's own
    pool chooses its device as a call in the main process does."""
    import multiprocessing
    monkeypatch.setattr(multiprocessing, 'parent_process', lambda: object())
    timings.update(cpu=(1e-2, 1000), mps=(2e-3, 1000))
    assert dev.choose_device(_tasks(1), 1) == 'mps'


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


@pytest.mark.parametrize('case, device, logged', [
    ('no gpu', 'cpu', 'Training on the CPU: torch finds no GPU on this machine.'),
    ('short', 'cpu', 'Training on the CPU: a training step of the first network took 1.0 ms on the CPU, so the call '
                     'needs at most 10.0 s of training there.'),
    ('timed', 'mps', 'Training on mps: a training step of the first network took 10.0 ms on the CPU, and 2.0 ms on mps.'),
])
def test_the_main_process_logs_the_device_that_it_chose(timings, monkeypatch, caplog, case, device, logged):
    if case == 'no gpu':
        monkeypatch.setattr(dev, 'accelerator', lambda: None)
    timings.update(cpu=(1e-3, 100) if case == 'short' else (1e-2, 1000), mps=(2e-3, 1000))
    with caplog.at_level('INFO', logger='neural_mi'):
        assert dev.choose_device(_tasks(1), 1) == device
    assert logged in caplog.text


def test_a_chunk_with_too_few_rows_is_not_the_network_that_is_timed(monkeypatch, caplog):
    """The rigorous correction trains no network on a chunk with too few rows. The call then times the first network
    that trains. It names no time when no network trains, because it stops with the reason of its chunks."""
    monkeypatch.setattr(dev, 'accelerator', lambda: 'mps')
    monkeypatch.setattr(dev, '_time', lambda task, device, threads, n_networks=1: task.settings['timed'])
    tasks = [Task(rows=None, settings={'max_epochs': 100, 'timed': timed}) for timed in (None, None, (1e-3, 100))]
    with caplog.at_level('INFO', logger='neural_mi'):
        assert dev.choose_device(tasks, 1) == 'cpu'
        assert 'a training step of the first network took 1.0 ms on the CPU' in caplog.text
        caplog.clear()
        assert dev.choose_device(tasks[:2], 1) == 'cpu' and not caplog.text


def test_timing_a_task_does_not_train_it():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1000, 3)).astype(np.float32)
    params = base_settings({'device': 'cpu', 'batch_size': 64})
    y = x + rng.standard_normal(x.shape).astype(np.float32)
    timed = run_training_task(Task(rows_of(x, y, params), params, time_steps=True))
    assert set(timed) == {'seconds_per_step', 'steps_per_epoch'}
    assert timed['seconds_per_step'] > 0
    assert timed['steps_per_epoch'] == math.ceil(int(1000 * params['train_fraction']) / 64)


def test_a_timed_step_holds_no_more_rows_than_the_task_trains_on(monkeypatch):
    """A training step takes Training(batch_size=...) rows and at most the training rows, so the timing of a task with
    4 rows and a batch size of 128 times steps of the training rows."""
    from neural_mi.training.split import held_out_rows
    from neural_mi.training.trainer import Trainer
    held, step = [], Trainer._step

    def recording(self, dataset, batch_idx, scaler):
        held.append(len(batch_idx))
        return step(self, dataset, batch_idx, scaler)

    monkeypatch.setattr(Trainer, '_step', recording)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3)).astype(np.float32)
    params = base_settings({'device': 'cpu', 'batch_size': 128})
    timed = run_training_task(Task(rows_of(x, x + rng.standard_normal(x.shape).astype(np.float32), params), params,
                                   time_steps=True))
    n_train = 4 - held_out_rows(4, params['train_fraction'])
    assert held and max(held) == n_train and timed['steps_per_epoch'] == 1


@pytest.mark.parametrize('n_rows, max_epochs, n_networks, expected', [(4, 1, 2, 2), (1000, 100, 1, 25)])
def test_the_timing_takes_no_more_steps_than_the_trainings_of_its_list(monkeypatch, n_rows, max_epochs, n_networks,
                                                                     expected):
    """Two networks that train one step each let the timing take two steps. A long training lets it take its 5 untimed
    and 20 timed steps."""
    from neural_mi.training.trainer import Trainer
    taken, step = [], Trainer._step

    def counting(self, dataset, batch_idx, scaler):
        taken.append(len(batch_idx))
        return step(self, dataset, batch_idx, scaler)

    monkeypatch.setattr(Trainer, '_step', counting)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n_rows, 3)).astype(np.float32)
    params = base_settings({'device': 'cpu', 'batch_size': 64, 'max_epochs': max_epochs})
    run_training_task(Task(rows_of(x, x + rng.standard_normal(x.shape).astype(np.float32), params), params,
                           time_steps=True, n_networks=n_networks))
    assert len(taken) == expected


def test_a_call_that_names_no_device_records_the_one_it_used():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1000, 3))
    result = nmi.mi(x, x + rng.standard_normal(x.shape), training=nmi.Training(max_epochs=3), seed=0,
                    show_progress=False, verbose=False)
    assert result.repeats['device'].tolist() == ['cpu']      # too short a call to time a GPU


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


@pytest.mark.parametrize('analysis, kwargs', [
    ('estimate', {}),
    ('lag', {'lag': range(-1, 2)}),
    ('dimensionality', {}),
])
def test_every_analysis_that_trains_asks_for_a_device(monkeypatch, analysis, kwargs):
    calls, seen = _device_spy(monkeypatch)
    x, y = _pair()
    function = nmi.dimensionality if analysis == 'dimensionality' else nmi.mi
    function(x, y, training=nmi.Training(max_epochs=2, batch_size=64), show_progress=False, verbose=False, **kwargs)
    assert calls, f"{analysis} never consulted choose_device"
    assert seen and set(seen) == {'cpu'}


def _memory_warnings(**run_kwargs):
    import warnings
    x, y = _pair()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x[:300], y[:300], training=nmi.Training(max_epochs=1, batch_size=64, dataset_device='auto'),
               show_progress=False, verbose=False, **run_kwargs)
    return [w for w in caught if 'sequential tasks' in str(w.message)]


def test_a_lag_call_gives_the_memory_warning_a_sweep_gives():
    sweep = _memory_warnings(n_repeats=22)
    lag = _memory_warnings(lag=range(-11, 11))
    assert len(sweep) == 1
    assert len(lag) == 1


@pytest.mark.parametrize('analysis, kwargs', [
    ('conditional', {}),
    ('lag', {'lag': range(-1, 2)}),
])
def test_a_call_chooses_its_device_once(monkeypatch, analysis, kwargs):
    """A conditional call trains two terms, and a lag call trains one network for each lag. Each call times the
    device once and trains every network on the choice (one_call)."""
    calls, seen = _device_spy(monkeypatch)
    x, y = _pair()
    settings = dict(training=nmi.Training(max_epochs=2, batch_size=64), show_progress=False, verbose=False)
    if analysis == 'conditional':
        nmi.conditional_mi(x, y, given=np.random.default_rng(1).standard_normal((400, 2)), **settings)
    else:
        nmi.mi(x, y, **settings, **kwargs)
    assert len(calls) == 1
    assert len(seen) > 1 and set(seen) == {'cpu'}


# A list of all device types we want to test
DEVICES = ["cuda", "mps", "cpu"]

def is_available(device: str) -> bool:
    """Helper function to check if a torch device is available."""
    if device == "cuda":
        return torch.cuda.is_available()
    if device == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if device == "cpu":
        return True
    return False

@pytest.mark.parametrize("target_device", DEVICES)
def test_get_device(target_device: str):
    """
    Tests that the get_device utility function correctly identifies and returns
    the specified torch.device, skipping if the hardware is unavailable.
    """
    if not is_available(target_device):
        pytest.skip(f"Device '{target_device}' not available on this system.")

    device = get_device(device_str=target_device)
    assert isinstance(device, torch.device)
    assert device.type == target_device

def test_get_device_without_a_name_is_the_cpu():
    """Which device a call trains on when it names none is chosen in neural_mi.analysis.runner."""
    assert get_device() == torch.device('cpu')
