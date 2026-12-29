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
import io
import logging
import os
import pickle
import sys
import threading
import warnings as _warnings

import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from neural_mi.messages import PASS_THROUGH, SIGNAL_WORDS, file, worker_log_init, enter_worker, in_worker, logger
from neural_mi.places import belongs, setting_place


def threads_per_worker(n_processes: int) -> int:
    """CPU threads for each of ``n_processes`` workers.

    PyTorch gives every process a pool of threads sized to the machine. Workers
    that each start such a pool oversubscribe the cores, and small networks then
    train more slowly in parallel than they would with one thread each. A worker
    therefore gets an equal share of the cores, or the ``OMP_NUM_THREADS`` a user
    set. A list such as ``4,2`` gives the threads of nested teams, and the first
    number counts here. A value without a positive whole number sets nothing. The
    count is set in each worker explicitly: how PyTorch reads
    ``OMP_NUM_THREADS`` on its own differs between platforms. The last digits of a
    sum depend on the number of threads, so an estimate can change with the number
    of workers unless ``OMP_NUM_THREADS`` is set.
    """
    own = os.environ.get('OMP_NUM_THREADS', '').split(',')[0].strip()
    if own.isdecimal() and int(own) > 0:
        return int(own)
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
    # A training in a worker makes a progress bar that does not show. The default lock of a progress bar is a semaphore
    # of the system. Each worker would make one for itself, and a pool stops its workers without letting them release
    # it. Python then reports a leaked semaphore when the script ends. A lock between the threads of the worker does
    # the same job for its bars and leaves nothing behind.
    tqdm.set_lock(threading.RLock())


def worker_pool(n_processes: int):
    """A ``spawn`` pool of ``n_processes`` workers, each with the parent's logging level, the words of the call for
    its streams and :func:`threads_per_worker` threads. Use it as a context manager. A script that calls the library
    outside its ``__main__`` guard is refused first (:func:`refuse_a_script_without_the_guard`)."""
    refuse_a_script_without_the_guard(n_processes)
    return mp.get_context('spawn').Pool(processes=n_processes, initializer=_init_worker,
                                        initargs=(logger.level, threads_per_worker(n_processes), dict(SIGNAL_WORDS)))


# A worker of a spawn pool imports the script of the main module under this name.
_WORKER_NAME = '__mp_main__'


def _for_a_worker(test: ast.expr):
    """What the condition ``test`` of an ``if`` gives in a worker, where ``__name__`` is ``'__mp_main__'``: True,
    False, or None where the condition reads anything else than ``__name__``. A comparison of ``__name__`` with a
    string, ``not``, ``and`` and ``or`` are read."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
        sides = [test.left, test.comparators[0]]
        names = [side for side in sides if isinstance(side, ast.Name) and side.id == '__name__']
        words = [side.value for side in sides if isinstance(side, ast.Constant) and isinstance(side.value, str)]
        if names and words:
            return (_WORKER_NAME == words[0]) == isinstance(test.ops[0], ast.Eq)
        return None
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _for_a_worker(test.operand)
        return None if inner is None else not inner
    if isinstance(test, ast.BoolOp):
        values = [_for_a_worker(value) for value in test.values]
        if isinstance(test.op, ast.And):
            return False if False in values else (True if all(v is True for v in values) else None)
        return True if True in values else (False if all(v is False for v in values) else None)
    return None


def _reached_by_a_worker(statements, line: int) -> bool:
    """Whether a worker that imports the script runs the statement at ``line``. ``statements`` are the statements
    of a block of the script. A worker skips a branch of an ``if`` whose condition it can read and that leads away
    from the line. Every other block runs, so the check reads the blocks around the line, such as ``try``, one by
    one."""
    for statement in statements:
        if not statement.lineno <= line <= getattr(statement, 'end_lineno', statement.lineno):
            continue
        if isinstance(statement, ast.If):
            in_body = any(s.lineno <= line <= s.end_lineno for s in statement.body)
            taken = _for_a_worker(statement.test)
            if taken is not None and taken != in_body:
                return False
            return _reached_by_a_worker(statement.body if in_body else statement.orelse, line)
        blocks = [getattr(statement, field) for field in ('body', 'orelse', 'finalbody') if getattr(statement, field, None)]
        blocks += [handler.body for handler in getattr(statement, 'handlers', ())]
        inner = [block for block in blocks if any(s.lineno <= line <= s.end_lineno for s in block)]
        return _reached_by_a_worker(inner[0], line) if inner else True
    return True


def refuse_a_script_without_the_guard(n_processes: int) -> None:
    """Refuse a pool of workers for a call that a worker would run again. A worker of a ``spawn`` pool imports the
    script of the main module under another name than ``'__main__'``, so it runs every statement of the top level
    that no condition on ``__name__`` keeps from it. It would run such a call again and start workers of its own
    before its start is done, and the pool would never return. The check reads the line of the script that the call
    runs from, in the frame of its top level, and the conditions on ``__name__`` around it (:func:`_reached_by_a_worker`).
    A guard with a second condition, a guard inside ``try`` and a call under the ``else`` of
    ``if __name__ != '__main__'`` keep the call from a worker. A notebook and an interactive session have no script,
    and a script that runs under another name, as a module run by ``runpy`` does, is no ``__main__``."""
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
        # The bytes of the file, so that the parser reads the encoding that the script declares, as Python does.
        with open(path, 'rb') as script:
            tree = ast.parse(script.read())
    except (OSError, SyntaxError, ValueError):
        return
    if not _reached_by_a_worker(tree.body, line):
        return
    raise RuntimeError(
        f"n_workers={n_processes} starts workers that import the script {os.path.basename(path)} again. Line {line} of "
        f"the script calls the library outside an `if __name__ == '__main__':` block, so every worker would run that "
        f"call again and the call would never return. Put the call inside such a block, as in:\n\n"
        f"if __name__ == '__main__':\n    result = nmi.mi(x, y, n_workers={n_processes})")


class _NamesToImport(pickle.Pickler):
    """Goes through the tasks of a pool in the way in which pickle sends them, without their data, and collects the
    classes and the functions of the caller that a worker has to import (``found``), each with the last setting named
    before it."""

    def __init__(self):
        super().__init__(io.BytesIO())
        self.found, self._setting = {}, None

    def persistent_id(self, value):
        """The hook that pickle calls for each value. A value with an id is not written."""
        if isinstance(value, (torch.Tensor, np.ndarray)):
            return 'data'
        if isinstance(value, str) and belongs(value)['classes']:
            self._setting = value
        elif (inspect.isclass(value) or inspect.isfunction(value)) and value.__module__.split('.')[0] != 'neural_mi':
            self.found.setdefault(value, self._setting)
        return None


def _first_not_found(pickled) -> int:
    """In a worker, the place of the first name of ``pickled`` that this process cannot import, or -1."""
    for place, name in enumerate(pickled):
        try:
            pickle.loads(name)
        except Exception:
            return place
    return -1


def refuse_what_no_worker_can_import(pool, tasks) -> None:
    """Refuse, before the first task, a class or a function of the caller in ``tasks`` that a worker cannot import. A
    task goes to a worker as a pickle, which contains a class or a function by its name. A worker that does not find
    the name ends without an answer, and the pool starts another one in its place, so the call would never return.
    One worker of ``pool`` therefore looks for every such name first."""
    names = _NamesToImport()
    try:
        names.dump(tasks)
    except Exception:
        # pickle stops at a function without a name and at a class that a function defines, which come last in
        # ``found``. It reports every other value that it cannot send when the pool sends the task.
        pass
    found, pickled = list(names.found), []
    for value in found:
        try:
            pickled.append(pickle.dumps(value))
        except Exception:
            break
    missing = pool.apply(_first_not_found, (pickled,)) if pickled else -1
    if missing < 0 and len(pickled) == len(found):
        return
    value = found[missing if missing >= 0 else len(pickled)]
    setting = names.found[value]
    raise RuntimeError(
        f"n_workers above 1 starts new processes, and none of them can import the "
        f"{'class' if inspect.isclass(value) else 'function'} {value.__qualname__}"
        f"{f' of {setting_place(setting)}' if setting else ''}. A worker imports a class or a function by its name. It "
        f"does not find one that a notebook, an interactive session or another function defines, or that stands in the "
        f"`if __name__ == '__main__':` block of a script. Define it in a module, a .py file that this session "
        f"imports, or pass n_workers=1.")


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
