# neural_mi/analysis/runner.py
"""The one function that runs a list of tasks, and the device that the tasks train on.

Every analysis of the library hands its tasks to :func:`run_tasks`. The runner calls ``worker(task)`` for each
task and returns the results in the order of the tasks. With more than one worker and more than one task it
opens one :func:`neural_mi.parallel.worker_pool`. It raises the warnings and the log messages of each worker in
the calling process (``CapturedTask`` and ``released``). It shows one progress bar. A list of tasks that runs
inside a task of another list runs in sequence and shows no bar (:func:`workers_for`).

Without a worker, the tasks are those of :func:`run_training_task`, and each trains one network. The runner then
chooses the device for them and warns before a long run in sequence that keeps its data on an accelerator.

An analysis hands its tasks over in steps (:func:`drive`). A step is a generator that yields a :class:`Batch` of
tasks and receives their results. The steps of every value of a list of the call wait together, so the tasks of
all of them go to the runner in one list, with the workers of the call, as the tasks of every pair of channels do.

The CPU is the default device. A GPU is used only when it is clearly faster for the call at hand. That depends
on the network, the batch size and how many workers would share the GPU, so it is measured instead of assumed.
The networks typical of neural data are small. On an Apple GPU they trained several times more slowly than on
the CPU. Parallel workers that share one GPU wait for each other, while each worker gets its own share of the
CPU.

A call that names a device keeps it. Otherwise the process that is about to run the first trainings of the call
times a few training steps of their first network on the CPU, with the threads that each worker would get, and
no more steps than these trainings take together. If
all these trainings together would take less than ``GPU_WORTH_SECONDS`` on the CPU, a GPU could save too little
to be worth timing, and the CPU is used. Otherwise the same steps are timed on the GPU. The GPU is used if it is
at least ``GPU_MARGIN`` times faster than the CPU workers together. The choice holds for the rest of the call
(:func:`one_call`). A worker process never times anything. It trains on the CPU unless its call named a device,
so that workers do not time a GPU that they all share or choose different devices. The device that the main
process chooses is logged at the info level, together with the reason for the choice.
"""
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any, Callable, Dict, Generator, List, NamedTuple, Optional, Sequence

import torch
from tqdm.auto import tqdm

from neural_mi.analysis.task import Task, run_training_task
from neural_mi.data.plan import TermRows
from neural_mi.defaults import default_of, setting
from neural_mi.devices import accelerator, storage_device
from neural_mi.estimators import trains_network
from neural_mi.messages import call_verbosity, logger, user_stacklevel
from neural_mi.parallel import (CapturedTask, in_worker, refuse_what_no_worker_can_import, released, threads_per_worker,
                                worker_pool)

GPU_WORTH_SECONDS = 120.0   # expected CPU training time below which a GPU is not timed
GPU_MARGIN = 1.5            # the GPU must beat the CPU workers together by this factor

# The device chosen for the current call, once the first trainings of the call chose it (one_call).
_CALL_DEVICE: ContextVar[Optional[Dict[str, str]]] = ContextVar('neural_mi_call_device', default=None)
# Whether an outer list of tasks has taken the workers, so that a list inside one of its tasks runs in sequence.
_CLAIMED: ContextVar[bool] = ContextVar('neural_mi_workers_claimed', default=False)


def run_tasks(tasks: Sequence[Any], worker: Optional[Callable[[Any], Any]] = None, *, n_workers: Optional[int] = None,
              desc: str = '', show_progress: bool = default_of('show_progress')) -> List[Any]:
    """Run ``worker(task)`` for every task and return the results in the order of the tasks.

    The list gets the workers that :func:`workers_for` gives it out of ``n_workers``. An unset ``n_workers``
    counts as one. With more than one worker the tasks run in one :func:`worker_pool`. The warnings and log messages of
    each task are then raised here. The list shows one progress bar unless it runs inside a task of another list.
    Without a ``worker`` the tasks are training tasks (:class:`neural_mi.analysis.task.Task`) of
    :func:`run_training_task`. The runner then gives them the device of the call (:func:`with_device`). It also warns
    before a long run in sequence that keeps its data on an accelerator.
    """
    tasks = list(tasks)
    if not tasks:
        return []
    n_workers = workers_for(len(tasks), n_workers or 1)
    with one_call():
        if worker is None:
            worker = run_training_task
            tasks = with_device(tasks, n_workers)
            _warn_memory(tasks, n_workers)
        claim = len(tasks) > 1 and not _CLAIMED.get()
        bar = dict(desc=desc, total=len(tasks), disable=not show_progress or not claim)
        token = _CLAIMED.set(_CLAIMED.get() or claim)
        try:
            if n_workers <= 1:
                return [worker(task) for task in tqdm(tasks, **bar)]
            with worker_pool(n_workers) as pool:
                refuse_what_no_worker_can_import(pool, tasks)
                return list(tqdm(released(pool.imap(CapturedTask(_Inside(worker)), tasks)), **bar))
        finally:
            _CLAIMED.reset(token)


class Batch(NamedTuple):
    """The tasks that one step of an analysis hands to the runner (:func:`drive`): the tasks, the function that runs
    each of them (None for training tasks, :func:`run_training_task`), the label of the progress bar and whether the
    bar shows."""
    tasks: List[Any]
    worker: Optional[Callable[[Any], Any]] = None
    desc: str = ''
    show_progress: bool = default_of('show_progress')


# A step of an analysis: it yields the batches of its tasks, receives the results of each, and returns what the
# analysis produced.
Steps = Generator[Batch, List[Any], Any]


def drive(runs: Sequence[Steps], *, n_workers: Optional[int] = None) -> List[Any]:
    """Run the steps of several analyses together and return what each of them returns, in their order.

    Each run is a generator that yields a :class:`Batch` and receives the results of its tasks. The batches that
    the runs hand over at one time go to the runner as one list for each function of the tasks
    (:func:`run_tasks`), with ``n_workers``. A run that needs the results of one batch before it builds the next,
    as the rounds of the fit of ``dimensionality()``, hands over its next batch with the next batches of the
    others."""
    runs = list(runs)
    returned: List[Any] = [None] * len(runs)
    waiting: Dict[int, Batch] = {}

    def advance(index: int, sent: Optional[List[Any]]) -> None:
        try:
            waiting[index] = next(runs[index]) if sent is None else runs[index].send(sent)
        except StopIteration as done:
            returned[index] = done.value

    for index in range(len(runs)):
        advance(index, None)
    while waiting:
        batches, answers = dict(waiting), {}
        waiting.clear()
        groups: Dict[Any, List[int]] = {}
        for index, batch in batches.items():
            groups.setdefault(batch.worker, []).append(index)
        for worker, members in groups.items():
            first = batches[members[0]]
            found = run_tasks([task for index in members for task in batches[index].tasks], worker,
                              n_workers=n_workers, desc=first.desc, show_progress=first.show_progress)
            start = 0
            for index in members:
                size = len(batches[index].tasks)
                answers[index] = found[start:start + size]
                start += size
        for index, found in answers.items():
            advance(index, found)
    return returned


def workers_for(n_tasks: int, n_workers: int) -> int:
    """The workers that a list of ``n_tasks`` tasks gets. The outermost list with more than one task gets
    ``n_workers``, at most one for each task. A list inside a task of that list runs in sequence."""
    if n_tasks <= 1 or _CLAIMED.get():
        return 1
    return max(1, min(n_workers, n_tasks))


class _Inside:
    """A worker that runs its task as part of an outer list, so that a list inside the task runs in sequence."""

    def __init__(self, worker: Callable[[Any], Any]):
        self.worker = worker

    def __call__(self, task):
        token = _CLAIMED.set(True)
        try:
            return self.worker(task)
        finally:
            _CLAIMED.reset(token)


@contextmanager
def one_call():
    """The scope of one call. The first trainings of the call that name no device choose one
    (:func:`choose_device`), and every later training of the call uses it. A scope inside another scope is part
    of the outer one."""
    if _CALL_DEVICE.get() is not None:
        yield
        return
    token = _CALL_DEVICE.set({})
    try:
        yield
    finally:
        _CALL_DEVICE.reset(token)


def with_device(tasks: List[Task], n_workers: int) -> List[Task]:
    """Training tasks with the device of the call when they name none. The first trainings of a call choose it
    with :func:`choose_device`, and the later ones of the same call reuse it (:func:`one_call`). Tasks that train no
    network choose none and compute on the CPU."""
    if not tasks or tasks[0].settings.get('device') is not None:
        return tasks
    networks = _networks(tasks)
    chosen = _CALL_DEVICE.get()
    device = chosen.get('device') if chosen is not None else None
    if device is None:
        device = choose_device(networks, n_workers) if networks else 'cpu'
        if chosen is not None and networks:
            chosen['device'] = device
    return [replace(task, settings={**task.settings, 'device': device}) for task in tasks]


def _networks(tasks: List[Task]) -> List[Task]:
    """The tasks that train a network. A grid over the estimator can mix them with estimates that train none."""
    return [task for task in tasks if trains_network(task.settings.get('estimator'))]


def _warn_memory(tasks: List[Task], n_workers: int) -> None:
    """Warn before a call trains more networks than ``warn_sequential_networks_above`` in sequence with their data on an
    accelerator.

    The networks of every batch of the call count (:func:`one_call`). A call whose preparation grid runs its
    trainings in several batches, such as a list of lags, therefore warns once, as one batch would.
    """
    networks = _networks(tasks)
    if n_workers > 1 or not networks:
        return
    settings = networks[0].settings
    where, most = setting(settings, 'dataset_device'), setting(settings, 'warn_sequential_networks_above')
    if storage_device(settings.get('device'), where).type == 'cpu':
        return
    scope = _CALL_DEVICE.get()
    count = len(networks)
    if scope is not None:
        before = scope.get('sequential', 0)
        scope['sequential'] = count = before + len(networks)
        if before > most:
            return
    if count <= most:
        return
    size = _nbytes(networks[0].rows)
    if size > 0:
        warnings.warn(
            f"This call trains {count} networks one after the other, more than "
            f"Training(warn_sequential_networks_above={most}), with Training(dataset_device='{where}') "
            f"(dataset ≈ {size / 1e9:.2f} GB). On accelerators, freed tensors may linger in the allocator cache "
            f"between networks and exhaust system memory. If you experience slowdown or a system freeze, set "
            f"Training(dataset_device='cpu').",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _nbytes(rows: TermRows) -> int:
    """The bytes that the streams of the plan of a task hold."""
    return sum(_data_nbytes(stream.data) for stream in rows.plan.streams.values())


def _data_nbytes(data) -> int:
    """The bytes of the data of one stream: a tensor, an array, or a list of them (a spike population)."""
    if isinstance(data, (tuple, list)):
        return sum(_data_nbytes(part) for part in data)
    if isinstance(data, torch.Tensor):
        return data.element_size() * data.nelement()
    return int(getattr(data, 'nbytes', 0) or 0)


def choose_device(tasks: List[Task], n_workers: int) -> str:
    """The device for these tasks, which train a network each, run ``n_workers`` at a time. The main process logs the
    device that it chooses, with the reason, at the info level."""
    if in_worker():
        return 'cpu'
    gpu = accelerator()
    if gpu is None:
        logger.info("Training on the CPU: torch finds no GPU on this machine.")
        return 'cpu'
    n_parallel = max(1, min(n_workers, len(tasks)))
    threads = threads_per_worker(n_parallel) if n_parallel > 1 else None
    # A chunk of a ladder with too few rows trains no network, so the call times the first network that trains.
    for first in tasks:
        timed = _time(first, 'cpu', threads, len(tasks))
        if timed is not None:
            break
    else:
        return 'cpu'                    # no network trains, so the call stops with the reason of its chunks
    cpu_step, steps_per_epoch = timed
    cpu_total = cpu_step * steps_per_epoch * first.settings['max_epochs'] * len(tasks) / n_parallel
    cpu_took = f"a training step of the first network took {cpu_step * 1e3:.1f} ms on the CPU" + (
        f", with {threads} thread(s) in each of {n_parallel} workers" if n_parallel > 1 else "")
    if cpu_total < GPU_WORTH_SECONDS:
        logger.info(f"Training on the CPU: {cpu_took}, so the call needs at most {cpu_total:.1f} s of training there. "
                    f"NeuralMI times {gpu} only when the training would take {GPU_WORTH_SECONDS:.0f} s or more on the "
                    f"CPU. Name a device to choose it yourself.")
        return 'cpu'
    gpu_step, _ = _time(first, gpu, None, len(tasks))
    device = gpu if cpu_step >= GPU_MARGIN * n_parallel * gpu_step else 'cpu'
    gpu_note = ", which the workers would share" if n_parallel > 1 else ""
    logger.info(f"Training on {'the CPU' if device == 'cpu' else device}: {cpu_took}, and {gpu_step * 1e3:.1f} ms "
                f"on {gpu}{gpu_note}. Name a device to choose it yourself.")
    return device


def _time(task: Task, device: str, threads: Optional[int], n_networks: int = 1):
    """Seconds per training step of the task's network on ``device`` and its steps per epoch, or None for a chunk of a
    ladder with too few rows (:func:`neural_mi.analysis.task.run_training_task`). The timing takes no more steps than
    the ``n_networks`` networks of the list train together. It keeps its messages to itself, because the network gives
    them again when it trains."""
    previous = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        with call_verbosity(False), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            timed = run_training_task(replace(task, settings={**task.settings, 'device': device}, time_steps=True,
                                              n_networks=n_networks))
    finally:
        torch.set_num_threads(previous)
    return (timed['seconds_per_step'], timed['steps_per_epoch']) if 'seconds_per_step' in timed else None
