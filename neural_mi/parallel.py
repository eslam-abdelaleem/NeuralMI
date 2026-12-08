# neural_mi/parallel.py
"""The worker pools the library runs work in, and a helper that dispatches tasks to one.

Every parallel path (sweeps, rigorous ladders, permutation tests, pairwise
channels, the terms and values of the named quantities) opens its pool with
:func:`worker_pool`, so every worker starts the same way: with the parent's
logging level, and with its share of the CPU threads.
"""
import importlib
import logging
import multiprocessing
import os
import platform
import sys
import tempfile
import warnings as _warnings
from typing import Any, Callable, List

import torch
import torch.multiprocessing as mp
from tqdm.auto import tqdm

from neural_mi.defaults import default_of
from neural_mi.messages import _PASS_THROUGH, _file, _worker_log_init, logger
from neural_mi.repeats import _enter_worker


_mp_configured = False

def _configure_multiprocessing() -> None:
    """Lazily configure multiprocessing for parallel pool creation.

    Called once, lazily, just before any Pool is created. Guarded by
    _mp_configured so it is idempotent even if several pools are opened
    in the same process (``parallel.worker_pool`` calls it before each one).
    """
    global _mp_configured
    if _mp_configured:
        return
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        # Already set, e.g. user called set_start_method themselves; respect it.
        logger.debug("Multiprocessing start method already set; skipping.")
    if platform.system() == "Darwin":
        # macOS spawn workers inherit the parent's TMPDIR which may point to an
        # app sandbox directory not accessible to child processes.
        custom_temp = tempfile.mkdtemp()
        os.environ["TMPDIR"] = custom_temp
        logger.debug(f"macOS: set TMPDIR={custom_temp} for spawn workers.")
    _mp_configured = True


def threads_per_worker(n_processes: int) -> int:
    """CPU threads for each of ``n_processes`` workers.

    PyTorch gives every process a pool of threads sized to the machine. Workers
    that each start such a pool oversubscribe the cores, and small networks then
    train more slowly in parallel than they would with one thread each. A worker
    therefore gets an equal share of the cores, or the ``OMP_NUM_THREADS`` a user
    set. The count is set in each worker explicitly: how PyTorch reads
    ``OMP_NUM_THREADS`` on its own differs between platforms.
    """
    if 'OMP_NUM_THREADS' in os.environ:
        return int(os.environ['OMP_NUM_THREADS'])
    return max(1, (os.cpu_count() or 1) // n_processes)


def _init_worker(level: int, n_threads: int) -> None:
    _worker_log_init(level)
    torch.set_num_threads(n_threads)


def worker_pool(n_processes: int):
    """A ``spawn`` pool of ``n_processes`` workers, each with the parent's logging level and
    :func:`threads_per_worker` threads. Use it as a context manager."""
    _configure_multiprocessing()
    return mp.get_context('spawn').Pool(processes=n_processes, initializer=_init_worker,
                                        initargs=(logger.level, threads_per_worker(n_processes)))


def dispatch_tasks(
    tasks: List[Any],
    fn: Callable[[Any], Any],
    n_workers: int = 1,
    show_progress: bool = default_of('show_progress'),
    desc: str = "Dispatching tasks",
) -> List[Any]:
    """Run ``fn`` over every item in *tasks*, in parallel when it pays off.

    Sequential (optionally ``tqdm``-wrapped) when ``n_workers <= 1`` or there
    is only one task, since a pool has nothing to gain in either case.
    Otherwise dispatches to a :func:`worker_pool` of ``n_workers``, using
    ``imap`` to preserve task order.

    Parameters
    ----------
    tasks : list
        One entry per unit of work. Each entry is passed as the single
        argument to *fn*; callers with multiple pieces of data per task
        should bundle them into one tuple/dict per task themselves (matching
        the convention already used by ``_run_pair_task_for_pool`` etc.).
    fn : Callable[[Any], Any]
        Must be a module-level function (not a closure or lambda) to be
        picklable across the ``spawn`` boundary. Receives one task and
        returns its result.
    n_workers : int, default=1
        Number of worker processes. ``<= 1`` runs sequentially in-process.
    show_progress : bool, default=True
        Show a ``tqdm`` progress bar.
    desc : str
        Progress bar label.

    Returns
    -------
    list
        Results in the same order as *tasks*.
    """
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []

    if n_workers <= 1 or n_tasks <= 1:
        return [
            fn(task)
            for task in tqdm(tasks, desc=desc, disable=not show_progress or n_tasks == 1)
        ]

    logger.info(f"Dispatching {n_tasks} tasks across {n_workers} workers...")
    with worker_pool(n_workers) as pool:
        return list(tqdm(
            released(pool.imap(CapturedTask(fn), tasks)), total=n_tasks, desc=desc, disable=not show_progress
        ))


# ---------------------------------------------------------------------------
# A worker keeps the warnings and the log messages of its task and hands them back with its result.
# ---------------------------------------------------------------------------

class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record.levelno, record.getMessage()))


class _Captured:
    """A worker's result with the warnings and log messages its task raised."""

    def __init__(self, result, caught, records):
        self.result = result
        self.caught = caught
        self.records = records


class CapturedTask:
    """Run a task function in a worker and keep what it warned or logged.

    Wrap the function handed to ``Pool.imap`` and pass the results through
    :func:`released`. The function itself must stay importable at module level
    so the wrapper pickles across a ``spawn`` boundary.
    """

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, task):
        _enter_worker()
        handler = _ListHandler()
        handlers = logger.handlers[:]
        logger.handlers = [handler]
        try:
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter('always')
                result = self.fn(task)
        finally:
            logger.handlers = handlers
        kept = [(w.category.__module__, w.category.__qualname__, str(w.message)) for w in caught]
        return _Captured(result, kept, handler.records)


def _category(module: str, qualname: str) -> type:
    try:
        obj = importlib.import_module(module)
        for part in qualname.split('.'):
            obj = getattr(obj, part)
        if isinstance(obj, type) and issubclass(obj, Warning):
            return obj
    except Exception:
        pass
    return UserWarning


# A worker's results are read inside a progress bar's loop, so tqdm's frames sit
# between the library and the caller too.
_TQDM_DIR = os.path.abspath(importlib.util.find_spec('tqdm').submodule_search_locations[0]) + os.sep


def _caller_location():
    """File, line and module of the first frame outside neural_mi, torch and tqdm."""
    frame = sys._getframe(1)
    while frame is not None and _file(frame).startswith(_PASS_THROUGH + (_TQDM_DIR,)):
        frame = frame.f_back
    if frame is None:
        return __file__, 1, __name__
    return frame.f_code.co_filename, frame.f_lineno, frame.f_globals.get('__name__', '__main__')


def released(results):
    """Yield worker results in order, raising each one's warnings and log messages here."""
    for item in results:
        if isinstance(item, _Captured):
            filename, lineno, module = _caller_location()
            for mod, qualname, text in item.caught:
                _warnings.warn_explicit(text, _category(mod, qualname), filename, lineno, module=module)
            for level, text in item.records:
                logger.log(level, text)
            yield item.result
        else:
            yield item
