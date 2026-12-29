"""Repeated messages.

One call can raise the same warning many times: every chunk of a rigorous ladder or every worker of a grid
hits the same condition. Within a call the first warning of each kind is shown when it happens, later ones
whose first sentence differs only in its numbers are counted, and the call ends with one line per kind giving
how often it was raised. A warning about a network that failed to train (TrainingFailedWarning) is shown for
each such network, and only an exact repeat of it is counted. A log message at the warning level or above is
counted as a warning is. A line of the log at the info or the debug level is shown each time. In IPython and
Jupyter the count runs over every call of a cell and the line comes when the cell ends. grouped_warnings() does
the same over a block of a script. Only messages raised during a NeuralMI call are grouped. A worker process
keeps its warnings and log messages and hands them back with its result, and they are raised again in the calling
process at the caller's line.
"""
import logging
import re as _re
import warnings as _warnings
from contextlib import contextmanager as _contextmanager

from neural_mi.messages import in_worker, logger


# A name in backticks, or a number. A digit of a name, such as the one of the signal `V1`, is no number.
_NAME_OR_NUMBER = _re.compile(r'`[^`]*`|(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')


_repeats = None          # the counts of the call in progress, or None


_session = None          # counts shared by the calls of a cell or a block, or None


def _kind(source: str, text: str, each_shown: bool = False) -> tuple:
    """A message's kind: its first sentence with the numbers taken out. Two
    messages that differ only further on, such as a curve warning with and without the note on its
    held-out rows, are one kind. A warning of a category that
    shows each of its warnings (``each_shown``, as :class:`neural_mi.exceptions.TrainingFailedWarning` does)
    is its own kind: it names one network, and two networks can differ only in the numbers of their labels."""
    if each_shown:
        return source, text
    return source, _NAME_OR_NUMBER.sub(lambda found: found[0] if found[0].startswith('`') else '#',
                                       _first_sentence(text))


class _Repeats:
    """Count, first text, channel and place of each kind of message raised during one call. The
    channel is the warning's category, or the log level of a log message. The place is the file and
    line a warning was shown at, None for a log message."""

    def __init__(self):
        self.seen = {}

    def first(self, kind: tuple, text: str, channel, where=None) -> bool:
        entry = self.seen.get(kind)
        if entry is None:
            self.seen[kind] = [1, text, channel, where]
            return True
        entry[0] += 1
        return False


class _RepeatFilter(logging.Filter):
    """Count the log messages at the warning level and above. Every line at a lower level passes."""

    def __init__(self, repeats: _Repeats):
        super().__init__()
        self.repeats = repeats

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING:
            return True
        text = record.getMessage()
        return self.repeats.first(_kind('log', text), text, record.levelno)


def _pass_on(previous, message, category, filename, lineno, file=None, line=None):
    """Hand a warning to whatever displayed or recorded warnings before the call."""
    original = getattr(_warnings, '_showwarning_orig', None)
    implementation = getattr(_warnings, '_showwarnmsg_impl', None)
    if previous is original and implementation is not None:
        # The standard display, or a catch_warnings(record=True) list such as
        # pytest's, both of which sit behind the unreplaced showwarning.
        implementation(_warnings.WarningMessage(message, category, filename, lineno, file, line))
    else:
        previous(message, category, filename, lineno, file, line)


def _first_sentence(text: str) -> str:
    return text.split('. ')[0].strip()


def _snippet(text: str, width: int = 90) -> str:
    head = _first_sentence(text)
    return head if len(head) <= width else head[:width].rstrip() + '...'


def _summarise(repeats: _Repeats, scope: str) -> None:
    """One line per repeated kind, through the channel of the message it counts: a warning of the
    same category, so that a filter on the category covers its count too, or a log line at the
    same level. A warning's count names the line its first occurrence named. At the end of a
    notebook cell no line of the caller's is running any more, and the count would otherwise name
    IPython's own file."""
    quotes = [_snippet(text) for _, text, _, _ in repeats.seen.values()]
    for quote, (count, text, channel, where) in zip(quotes, repeats.seen.values()):
        if count > 1:
            # Two kinds can begin with the same words. The line then quotes the whole sentence.
            quote = quote if quotes.count(quote) == 1 else _first_sentence(text)
            line = f"'{quote}' was raised {count} times in this {scope} and shown once."
            if isinstance(channel, type):
                _warnings.warn_explicit(line, channel, *where)
            else:
                logger.log(channel, line)


@_contextmanager
def collect_repeats():
    """Show each kind of warning, and each kind of log message at the warning level or above, once per call and
    count the rest.

    Inside a notebook cell or a :func:`grouped_warnings` block the count is
    shared with the other calls there and reported when that scope ends.
    Filters still apply as usual: an ignored warning is never counted and an
    ``error`` filter raises at the first occurrence. A call nested inside
    another, or running inside a worker, leaves the counting to the outer one.
    """
    global _repeats
    if _repeats is not None or in_worker():
        yield
        return
    repeats = _session if _session is not None else _Repeats()
    previous = _warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if repeats.first(_kind(category.__name__, text, getattr(category, 'each_shown', False)), text, category,
                         (filename, lineno)):
            _pass_on(previous, message, category, filename, lineno, file, line)

    log_filter = _RepeatFilter(repeats)
    _repeats = repeats
    _warnings.showwarning = show
    logger.addFilter(log_filter)
    # Python shows a warning once per line and text unless a filter says
    # otherwise, and holds the exact repeats back before showwarning could count
    # them. A filter that lets every raise through, last in the list, reaches only
    # the warnings no filter of the caller's matches first.
    every_raise = ('always', None, Warning, None, 0)
    added = every_raise not in _warnings.filters
    if added:
        _warnings.filterwarnings('always', append=True)
    try:
        yield
    finally:
        if added:
            _drop_last(_warnings.filters, every_raise)
        if _warnings.showwarning is show:
            _warnings.showwarning = previous
        logger.removeFilter(log_filter)
        _repeats = None
        if repeats is not _session:
            _summarise(repeats, 'call')


def _drop_last(filters: list, entry: tuple) -> None:
    """Take the last copy of ``entry`` out of the warning filters, the one :func:`collect_repeats` added
    at the end, and tell the warnings machinery its filters changed."""
    for i in range(len(filters) - 1, -1, -1):
        if filters[i] == entry:
            del filters[i]
            break
    _warnings._filters_mutated()


def groups_repeats(fn):
    """Run a public function inside :func:`collect_repeats`, as :func:`neural_mi.engine.run` is."""
    import functools

    @functools.wraps(fn)
    def grouped(*args, **kwargs):
        with collect_repeats():
            return fn(*args, **kwargs)
    return grouped


@_contextmanager
def grouped_warnings():
    """Show each kind of NeuralMI warning once across several calls.

    Every call of a function of the library inside the block shares one count.
    Each kind of warning is shown the first time that it comes up. Later ones
    whose first sentence differs only in its numbers are counted, and so are
    exact repeats. The block ends with one line per kind that gives the count.
    A warning about a network that failed to train
    (:class:`~neural_mi.exceptions.TrainingFailedWarning`) is shown for each
    such network, and only an exact repeat of it is counted.
    A log message at the warning level or above is counted as a warning is. A
    line of the log at the info or the debug level is shown each time. Messages
    raised outside a NeuralMI call are left alone. Notebook cells are grouped
    this way without it. It is meant for loops in scripts::

        with nmi.grouped_warnings():
            for seed in range(10):
                nmi.mi(x, y, seed=seed)
    """
    global _session
    if _session is not None or in_worker():
        yield
        return
    _session = _Repeats()
    try:
        yield
    finally:
        session, _session = _session, None
        _summarise(session, 'block')


class _CellRepeats(_Repeats):
    """The counts of one IPython cell."""


def _start_cell(*_):
    global _session
    if _session is None and not in_worker():
        _session = _CellRepeats()


def _end_cell(*_):
    global _session
    if isinstance(_session, _CellRepeats):
        session, _session = _session, None
        _summarise(session, 'cell')


def _group_repeats_by_cell(shell=None) -> bool:
    """In IPython and Jupyter, share the count of repeated messages over each cell.

    Called once when ``neural_mi`` is imported. Returns whether the cell hooks
    were registered by this call.
    """
    if shell is None:
        try:
            from IPython import get_ipython
        except ImportError:
            return False
        shell = get_ipython()
    if shell is None or getattr(shell, '_neural_mi_groups_cells', False):
        return False
    shell.events.register('pre_run_cell', _start_cell)
    shell.events.register('post_run_cell', _end_cell)
    shell._neural_mi_groups_cells = True
    return True


_group_repeats_by_cell()
