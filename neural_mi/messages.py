# neural_mi/messages.py
"""The library's messages: its logger, its warnings and the rule that separates them.

The library reports through two channels. What the library is doing is a log message of the logger
``neural_mi``. One switch sets how much of it is shown: :func:`set_verbosity` for the session, or ``verbose=``
for one call. Anything that may change how a result should be read is a Python warning, whatever the level of
the logger, so that a filter of the ``warnings`` module can silence it or turn it into an error. A call that
cannot proceed raises an exception that gives the reason.

A message is written for a person who uses the library for the first time. It says what the call received and
what the library needs, in the names of the library.
"""
import concurrent.futures
import contextlib
import importlib.util
import logging
import multiprocessing
import os
import sys
import warnings
from collections import OrderedDict
from contextlib import contextmanager as _contextmanager
from typing import Dict, Optional, Union

from neural_mi.places import listed_as, plain, wrong_value


def setup_logger(level: int = logging.INFO) -> logging.Logger:
    """Sets up and configures a logger instance.

    This function creates a logger with a specified name and level, and attaches
    a console handler to it. It ensures that handlers are not duplicated if
    the logger has already been configured.

    Parameters
    ----------
    level : int, optional
        The logging level, as defined in the `logging` module (e.g.,
        `logging.INFO`, `logging.DEBUG`). Defaults to `logging.INFO`.

    Returns
    -------
    logging.Logger
        A configured logger instance.
    """
    logger = logging.getLogger('neural_mi')

    # Avoid adding multiple handlers if the logger is already configured
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # Use stderr so library output does not pollute stdout (e.g. when stdout is piped)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)

    # Create a formatter and set it for the handler
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)

    # Add the handler to the logger
    logger.addHandler(handler)

    return logger


# The words of the call for its streams, as in {'x': 'source', 'y': 'target', 'w': 'given'}. A message of the data
# layer names a signal with them (signal_name). The engine sets them for each call (signal_words), and every worker
# of the call starts with them (neural_mi.parallel.worker_pool).
SIGNAL_WORDS: Dict[str, str] = {}


@_contextmanager
def signal_words(words: Dict[str, str]):
    """Name the streams of one call with ``words`` in every message of the data layer."""
    previous = dict(SIGNAL_WORDS)
    SIGNAL_WORDS.clear()
    SIGNAL_WORDS.update(words)
    try:
        yield
    finally:
        SIGNAL_WORDS.clear()
        SIGNAL_WORDS.update(previous)


def signal_name(stream: str) -> str:
    """The name of the stream ``stream`` in a message: the argument of the call that took its signal."""
    return f"`{SIGNAL_WORDS.get(stream, stream)}`"


def words_of(streams) -> str:
    """The word of rows that contain the values of ``streams``, for :func:`signal_words`: the words of the call for
    these streams, joined so that :func:`signal_name` writes each of them as a name."""
    return '` and `'.join(dict.fromkeys(SIGNAL_WORDS.get(stream, stream) for stream in streams))


def streams_of_each_signal(streams) -> 'OrderedDict[str, list]':
    """The streams ``streams`` by the signal that a message names: the first stream of each signal with every stream
    that reads this signal, in their order. Two streams read one signal when one argument of the call took the signal
    of both (:func:`signal_name`). The pairs of the channels of one recording read the recording as X and as Y
    (neural_mi/analysis/pairwise.py), and under a lag the call reads it as Y the lag later
    (engine._run_preparation_grid). A message describes such a signal once."""
    first, out = {}, OrderedDict()
    for name in streams:
        out.setdefault(first.setdefault(signal_name(name), name), []).append(name)
    return out


def function_name(value) -> str:
    """The text that names a function or a class of the caller where the library keeps no copy of it: its module and
    its qualified name, as in '__main__.smooth'."""
    return f"{getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', repr(value))}"


def as_written(value) -> str:
    """The value of a setting in a message that repeats the call, as in ``Model(custom_encoder=MyEncoder)``: a function
    or a class by its name, and every other value as Python writes it."""
    return getattr(value, '__name__', repr(value))


# The library's logger. It shows warnings and errors until nmi.set_verbosity() asks for more.
logger = setup_logger(level=logging.WARNING)

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
# torch calls back into the library (a network's forward runs under
# torch.nn.Module.__call__), so its frames are passed through as well. So are those of
# contextlib, which runs a function of the library under a context, as the figures do.
_TORCH_DIR = os.path.abspath(importlib.util.find_spec('torch').submodule_search_locations[0]) + os.sep
PASS_THROUGH = (_PACKAGE_DIR, _TORCH_DIR, os.path.abspath(contextlib.__file__))
# The standard-library code that runs a task inside a worker process.
_WORKER_RUNNERS = tuple(os.path.dirname(os.path.abspath(m.__file__)) + os.sep
                        for m in (multiprocessing, concurrent.futures))


def file(frame) -> str:
    return os.path.abspath(frame.f_code.co_filename)


def user_stacklevel() -> int:
    """The `stacklevel` that points a warning at the first frame outside neural_mi.

    Pass it inside the call, as ``warnings.warn(message, category,
    stacklevel=user_stacklevel())``, so that level 1 is the function issuing the
    warning. The warning then names the line of the caller's own code that led
    to it, however deep in the library it was raised, and through any torch
    code the library runs under, such as a network's forward. A worker process has no
    caller's code above the library, only the machinery that runs its task, so
    there the warning names the library's entry point for that task.
    """
    frame = sys._getframe(1)
    level = 1
    last_library = None
    while frame is not None and file(frame).startswith(PASS_THROUGH):
        if file(frame).startswith(_PACKAGE_DIR):
            last_library = level
        frame = frame.f_back
        level += 1
    if frame is not None and last_library is not None and file(frame).startswith(_WORKER_RUNNERS):
        return last_library
    return level

def warn_ignored_settings(which: str) -> None:
    """Warn about settings that the call does not read. ``which`` names them and says why."""
    warnings.warn(f"These settings have no effect in this call and are ignored: {which}.", UserWarning,
                  stacklevel=user_stacklevel())


_VALID_VERBOSITY_LEVELS = {
    0: logging.CRITICAL, 1: logging.ERROR, 2: logging.WARNING,
    3: logging.INFO, 4: logging.DEBUG,
    'critical': logging.CRITICAL, 'error': logging.ERROR,
    'warning': logging.WARNING, 'info': logging.INFO, 'debug': logging.DEBUG
}

def set_verbosity(level: Union[int, str]):
    """Sets the global verbosity level for the library's logger.

    This function provides a simple way to control the logging output of the
    entire library.

    Parameters
    ----------
    level : int or str
        The desired verbosity level: ``'critical'``, ``'error'``, ``'warning'``,
        ``'info'`` or ``'debug'``, or an integer from 0 (``'critical'``) to 4
        (``'debug'``). A level in capitals reads the same.

    Raises
    ------
    ValueError or TypeError
        If ``level`` is none of these levels.
    """
    key = level.lower() if isinstance(level, str) else plain(level)
    # A bool is no level. True equals the number 1, so the table of the levels would read it as 'error'.
    word_or_number = isinstance(key, (str, int, float)) and not isinstance(key, bool)
    if not word_or_number or key not in _VALID_VERBOSITY_LEVELS:
        words = listed_as([repr(word) for word in _VALID_VERBOSITY_LEVELS if isinstance(word, str)], 'or')
        raise (ValueError if word_or_number else TypeError)(wrong_value(
            'set_verbosity(level=...)', level, f"{words}, or a whole number from 0 to 4"))
    log_level = _VALID_VERBOSITY_LEVELS[key]
    logger.setLevel(log_level)
    for handler in logger.handlers:
        handler.setLevel(log_level)


# Whether this process is a worker of neural_mi.parallel.worker_pool. The initializer of the pool sets it.
_IN_WORKER = False


def enter_worker() -> None:
    """Mark this process as a worker of :func:`neural_mi.parallel.worker_pool`."""
    global _IN_WORKER
    _IN_WORKER = True


def in_worker() -> bool:
    """Whether this process is a worker of :func:`neural_mi.parallel.worker_pool`."""
    return _IN_WORKER


def worker_log_init(level: int) -> None:
    """Give a worker process the parent's logging level.

    A ``spawn`` worker imports this module fresh and starts at the library's
    default level. Without this, a level the parent chose would not reach the
    workers, and a parent at INFO or ERROR would get the workers' output at
    WARNING. Runs once per worker process, from :func:`neural_mi.parallel.worker_pool`.
    """
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)


@_contextmanager
def call_verbosity(verbose: Optional[bool]):
    """The log level of one call: INFO for True, WARNING for False, unchanged for None."""
    if verbose is None:
        yield
        return
    level = logging.INFO if verbose else logging.WARNING
    previous, handlers = logger.level, [h.level for h in logger.handlers]
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(previous)
        for handler, handler_level in zip(logger.handlers, handlers):
            handler.setLevel(handler_level)


