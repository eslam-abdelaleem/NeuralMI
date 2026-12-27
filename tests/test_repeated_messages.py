"""A call shows each kind of warning once and counts the repeats. It counts a log message at the warning level or
above in the same way and shows every line of the log at a lower level.

The count comes through the channel of the message it counts: a warning of the
same category for a warning, a log line at the same level for a log message.
"""
import logging
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.messages import logger
from neural_mi.repeats import collect_repeats

CAPPED = 'training rows, so a batch holds'
COUNTED = 'shown once'


def _messages(caught, part, counts=False):
    """The caught warnings containing ``part``: the counts of repeats, or the warnings themselves."""
    return [w for w in caught if part in str(w.message) and (COUNTED in str(w.message)) == counts]


def _small_rigorous(n_workers):
    # 300 samples and batches of 256: every rung past gamma=1 caps its batch,
    # so the same warning comes up once per chunk.
    x, y, _ = nmi.generators.generate_correlated_gaussians(300, 2, 1.0, use_torch=False, seed=0)
    return nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=range(1, 6), min_fit_points=3),
                  training=nmi.Training(max_epochs=2, batch_size=256), n_workers=n_workers, seed=0,
                  show_progress=False)


def _run_recording(n_workers, caplog):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with caplog.at_level(logging.WARNING, logger='neural_mi'):
            _small_rigorous(n_workers)
    return caught, [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize('n_workers', [1, 2], ids=['in-process', 'workers'])
def test_a_repeated_warning_is_shown_once_and_counted(n_workers, caplog):
    caught, _ = _run_recording(n_workers, caplog)
    assert len(_messages(caught, CAPPED)) == 1
    [count] = _messages(caught, 'Training(batch_size=256)', counts=True)
    assert 'times in this call' in str(count.message) and count.category is UserWarning


def test_a_warning_from_a_worker_names_the_callers_line(caplog):
    caught, _ = _run_recording(2, caplog)
    capped = _messages(caught, CAPPED)
    assert capped and capped[0].filename == __file__


def test_messages_that_differ_beyond_their_numbers_are_all_shown():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with collect_repeats():
            for n in (10, 20, 30):
                warnings.warn(f"value {n} is too large", UserWarning)
            warnings.warn("something else", UserWarning)
    assert [str(w.message) for w in caught] == [
        'value 10 is too large', 'something else',
        "'value 10 is too large' was raised 3 times in this call and shown once."]


def test_an_exact_repeat_is_counted():
    """Python holds back a warning repeated with the same text at the same line unless a filter says
    otherwise, before showwarning could count it. Tutorial 02's grid said a warning was raised 5 times
    where it was raised 45. Every raise is counted now, and the call leaves the filters as it found
    them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        with collect_repeats():
            for _ in range(4):
                warnings.warn("value 1 is too large", UserWarning)
        left = list(warnings.filters)
    assert [str(w.message) for w in caught] == [
        'value 1 is too large', "'value 1 is too large' was raised 4 times in this call and shown once."]
    assert left == []


def test_messages_that_share_their_first_sentence_have_one_count_line():
    """A curve warning with and without the note on its held-out rows is one kind. The call used to end
    with two count lines quoting the same words."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with collect_repeats():
            for note in ('', ' The curve scores only 5 held-out rows.', '', ' The curve scores only 9 held-out rows.'):
                warnings.warn(f"The held-out MI approached its top slowly. Read at epoch 3.{note}", UserWarning)
    assert [str(w.message) for w in caught] == [
        'The held-out MI approached its top slowly. Read at epoch 3.',
        "'The held-out MI approached its top slowly' was raised 4 times in this call and shown once."]


def test_an_error_filter_still_raises_at_the_first_occurrence():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(UserWarning, match='value 1'):
            with collect_repeats():
                warnings.warn("value 1 is too large", UserWarning)


def test_an_ignored_warning_is_neither_shown_nor_counted():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('ignore')
        with collect_repeats():
            for n in (1, 2):
                warnings.warn(f"value {n} is too large", UserWarning)
        warnings.simplefilter('always')     # a count raised now would be recorded
    assert not caught


def test_a_repeated_log_message_is_shown_once_and_counted_at_its_level(caplog):
    with caplog.at_level(logging.WARNING, logger='neural_mi'):
        with collect_repeats():
            for n in (1, 2, 3):
                logger.error(f"rung {n} failed")
    records = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert records == [(logging.ERROR, 'rung 1 failed'),
                       (logging.ERROR, "'rung 1 failed' was raised 3 times in this call and shown once.")]


@pytest.mark.parametrize('level', [logging.DEBUG, logging.INFO])
def test_a_line_of_the_log_below_the_warning_level_is_shown_each_time(caplog, level):
    """Pins what stays: the log says what the library does, and nmi.set_verbosity alone sets how much of it is shown."""
    with caplog.at_level(level, logger='neural_mi'):
        with collect_repeats():
            for n in (1, 2, 2):
                logger.log(level, f"rung {n} starts")
    assert [r.getMessage() for r in caplog.records] == ['rung 1 starts', 'rung 2 starts', 'rung 2 starts']


def test_a_nested_call_leaves_the_counting_to_the_outer_one(caplog):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with caplog.at_level(logging.WARNING, logger='neural_mi'):
            with collect_repeats():
                warnings.warn("value 1 is too large", UserWarning)
                with collect_repeats():
                    warnings.warn("value 2 is too large", UserWarning)
    assert [str(w.message) for w in caught] == [
        'value 1 is too large', "'value 1 is too large' was raised 2 times in this call and shown once."]


# ---------------------------------------------------------------------------
# Across calls: a notebook cell or a grouped_warnings() block
# ---------------------------------------------------------------------------

def _three_calls():
    """Three NeuralMI calls that each raise the same kind of warning once."""
    for n in (10, 20, 30):
        with collect_repeats():
            warnings.warn(f"Only {n} samples reach the estimator.", UserWarning)


def _shown_and_summary(caught, scope):
    shown = _messages(caught, 'reach the estimator')
    summary = _messages(caught, f'was raised 3 times in this {scope}', counts=True)
    return len(shown), len(summary)


def test_a_block_shows_a_warning_repeated_across_calls_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with nmi.grouped_warnings():
            _three_calls()
    assert _shown_and_summary(caught, 'block') == (1, 1)


def test_without_a_block_each_call_shows_its_own(caplog):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _three_calls()
    assert len(_messages(caught, 'reach the estimator')) == 3


class _Shell:
    """Stands in for IPython's shell: it keeps the registered cell callbacks."""

    class _Events:
        def __init__(self):
            self.callbacks = {}

        def register(self, name, fn):
            self.callbacks.setdefault(name, []).append(fn)

    def __init__(self):
        self.events = self._Events()

    def run_cell(self, body):
        for fn in self.events.callbacks.get('pre_run_cell', []):
            fn(None)
        try:
            body()
        finally:
            for fn in self.events.callbacks.get('post_run_cell', []):
                fn(None)


def test_a_notebook_cell_shows_a_warning_repeated_across_calls_once():
    from neural_mi.repeats import _group_repeats_by_cell
    shell = _Shell()
    assert _group_repeats_by_cell(shell)
    assert not _group_repeats_by_cell(shell)          # registered once
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        shell.run_cell(_three_calls)
    assert _shown_and_summary(caught, 'cell') == (1, 1)
    # The count names the line the warning first named, not the code that ends the cell.
    [shown] = _messages(caught, 'reach the estimator')
    [summary] = _messages(caught, 'was raised 3 times in this cell', counts=True)
    assert (summary.filename, summary.lineno) == (shown.filename, shown.lineno)


def test_a_cell_leaves_warnings_outside_neural_mi_calls_alone():
    from neural_mi.repeats import _group_repeats_by_cell
    shell = _Shell()
    _group_repeats_by_cell(shell)

    def body():
        for _ in range(3):
            warnings.warn("A warning of the user's own.", UserWarning)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        shell.run_cell(body)
    assert len([w for w in caught if "user's own" in str(w.message)]) == 3


# ---------------------------------------------------------------------------
# The log level of a call
# ---------------------------------------------------------------------------

def _logged_during_a_call(verbose):
    from neural_mi.messages import call_verbosity
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.levelname)

    keep = Keep(level=logging.DEBUG)
    logger.addHandler(keep)
    try:
        with call_verbosity(verbose):
            logger.info("an informational message")
            logger.warning("a warning")
    finally:
        logger.removeHandler(keep)
    return records


@pytest.mark.parametrize('verbose, shown', [(None, []), (False, ['WARNING']),
                                            (True, ['INFO', 'WARNING'])])
def test_set_verbosity_holds_unless_a_call_asks_for_a_level(verbose, shown):
    previous = logger.level
    nmi.set_verbosity('error')
    try:
        assert _logged_during_a_call(verbose) == shown
        assert logger.level == logging.ERROR          # restored after the call
    finally:
        logger.setLevel(previous)
        for handler in logger.handlers:
            handler.setLevel(previous)


@pytest.mark.parametrize('level, expected', [('debug', logging.DEBUG), ('info', logging.INFO),
                                             ('warning', logging.WARNING), ('error', logging.ERROR),
                                             ('critical', logging.CRITICAL), ('INFO', logging.INFO),
                                             (3, logging.INFO)])
def test_set_verbosity_reads_a_level_in_lower_case_in_capitals_or_as_a_number(level, expected):
    previous = logger.level
    try:
        nmi.set_verbosity(level)
        assert logger.level == expected
    finally:
        logger.setLevel(previous)
        for handler in logger.handlers:
            handler.setLevel(previous)


def test_set_verbosity_refuses_an_unknown_level_and_lists_the_levels():
    with pytest.raises(ValueError, match="'critical', 'error', 'warning', 'info', 'debug'"):
        nmi.set_verbosity('loud')


@pytest.mark.parametrize('level', [True, False, np.bool_(True)])
def test_set_verbosity_refuses_a_bool_and_keeps_the_level(level):
    """A bool is no level. True equals the number 1, the level of errors, so it would make the library quieter."""
    previous = logger.level
    with pytest.raises(ValueError, match=rf"Invalid verbosity level: {level!r}. Expected an integer from 0 to 4"):
        nmi.set_verbosity(level)
    assert logger.level == previous


def test_create_dataset_groups_its_repeats_like_run(monkeypatch):
    """A loop of create_dataset calls in one block shows each warning once."""
    import numpy as np
    from neural_mi.data import create_dataset, grid
    original = grid.resolve_step_size

    def warning_step(*args, **kwargs):
        warnings.warn("A data warning raised on every call.", UserWarning)
        return original(*args, **kwargs)

    monkeypatch.setattr(grid, 'resolve_step_size', warning_step)
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((400, 2)), rng.standard_normal((400, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with nmi.grouped_warnings():
            for _ in range(3):
                create_dataset(nmi.Continuous(x), nmi.Continuous(y), window_size=5)
    assert len(_messages(caught, 'on every call')) == 1
    assert len(_messages(caught, 'in this block', counts=True)) == 1


@pytest.mark.parametrize('n_workers', [1, 2])
def test_a_warning_about_a_setting_comes_once_with_any_number_of_workers(n_workers):
    """A call resolves its streams once, in its own process, so the warning about a spike setting that the
    binned form does not read comes once and with no count of repeats, with one worker or two."""
    import numpy as np
    rng = np.random.default_rng(0)
    x = [np.sort(rng.uniform(0, 20, 100)) for _ in range(3)]
    settings = {'bin_size': 0.1, 'max_spikes_per_window': 7}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(nmi.Spikes(x, **settings), nmi.Spikes(x[::-1], **settings), window_size=1.0,
               n_repeats=4,
               model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
               training=nmi.Training(max_epochs=1, patience=1), n_workers=n_workers, seed=0, show_progress=False)
    assert len([w for w in caught if 'given but not used' in str(w.message)]) == 1
