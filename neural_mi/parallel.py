# neural_mi/parallel.py
"""The worker pools the library runs work in, and how a worker returns its messages.

Every parallel path (grids, rigorous ladders, permutation tests, pairwise
channels, the terms and values of the quantities over time) opens its pool with
:func:`worker_pool`, so every worker starts the same way: with the parent's
logging level, and with its share of the CPU threads.
"""
import ast
import importlib
import inspect
import logging
import os
import sys
import warnings as _warnings

import torch
import torch.multiprocessing as mp

from neural_mi.messages import PASS_THROUGH, SIGNAL_WORDS, file, worker_log_init, enter_worker, in_worker, logger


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


def process_threads() -> int:
    """The CPU threads that the library gives this process: in a worker of :func:`worker_pool` its share of the
    cores, and in any other process the threads of a call that runs alone, ``threads_per_worker(1)``."""
    return torch.get_num_threads() if in_worker() else threads_per_worker(1)


def _init_worker(level: int, n_threads: int, words: dict) -> None:
    enter_worker()
    worker_log_init(level)
    torch.set_num_threads(n_threads)
    SIGNAL_WORDS.update(words)


def worker_pool(n_processes: int):
    """A ``spawn`` pool of ``n_processes`` workers, each with the parent's logging level, the words of the call for
    its streams and :func:`threads_per_worker` threads. Use it as a context manager. A script that calls the library
    outside its ``__main__`` guard is refused first (:func:`refuse_a_script_without_the_guard`)."""
    refuse_a_script_without_the_guard(n_processes)
    return mp.get_context('spawn').Pool(processes=n_processes, initializer=_init_worker,
                                        initargs=(logger.level, threads_per_worker(n_processes), dict(SIGNAL_WORDS)))


def _is_the_guard(test: ast.expr) -> bool:
    """Whether ``test`` is ``__name__ == '__main__'``, in either order."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    sides = [test.left, test.comparators[0]]
    return (any(isinstance(side, ast.Name) and side.id == '__name__' for side in sides)
            and any(isinstance(side, ast.Constant) and side.value == '__main__' for side in sides))


def refuse_a_script_without_the_guard(n_processes: int) -> None:
    """Refuse a pool of workers for a call that a script makes at its top level, outside an
    ``if __name__ == '__main__':`` block. A worker of a ``spawn`` pool imports that script again, so it would run the
    call again and start workers of its own before its start is done. The pool would never return. The check reads
    the line of the script that the call runs from, in the frame of its top level. A notebook and an interactive
    session have no script, and a script that runs under another name, as a module run by ``runpy`` does, is no
    ``__main__``."""
    main = sys.modules.get('__main__')
    path = getattr(main, '__file__', None)
    if not path or not os.path.isfile(path):
        return
    frame, line = inspect.currentframe(), None
    while frame is not None:
        if (frame.f_code.co_name == '<module>' and frame.f_globals.get('__name__') == '__main__'
                and os.path.abspath(frame.f_code.co_filename) == os.path.abspath(path)):
            line = frame.f_lineno
            break
        frame = frame.f_back
    if line is None:
        return
    try:
        tree = ast.parse(open(path).read())
    except (OSError, SyntaxError, ValueError):
        return
    if any(isinstance(node, ast.If) and _is_the_guard(node.test) and node.lineno <= line <= node.end_lineno
           for node in tree.body):
        return
    raise RuntimeError(
        f"n_workers={n_processes} starts workers that import the script {os.path.basename(path)} again. Line {line} of "
        f"the script calls the library outside an `if __name__ == '__main__':` block, so every worker would run that "
        f"call again and the call would never return. Put the call inside such a block, as in:\n\n"
        f"if __name__ == '__main__':\n    result = nmi.mi(x, y, n_workers={n_processes})")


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
    while frame is not None and file(frame).startswith(PASS_THROUGH + (_TQDM_DIR,)):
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
