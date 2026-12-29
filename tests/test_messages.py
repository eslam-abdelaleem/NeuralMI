# tests/test_messages.py
"""How the library speaks: a warning for what changes how a result reads, a line of the log for what a call did."""
import ast
import logging
import pathlib
import subprocess
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import neural_mi as nmi
from tests.helpers import FAST, KSG, noisy_copy

X, Y = noisy_copy(n=300)
TIED = np.round(X)                              # KSG warns about equal values in each call


@pytest.fixture
def level():
    before = nmi.logger.level, [handler.level for handler in nmi.logger.handlers]
    yield
    nmi.logger.setLevel(before[0])
    for handler, own in zip(nmi.logger.handlers, before[1]):
        handler.setLevel(own)


def caught(call):
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter('always')
        call()
    return found


@pytest.mark.parametrize('call', [
    lambda: nmi.mi(TIED, Y, **KSG),
    lambda: nmi.visualize.plot_embeddings(X, ax=plt.figure().gca(), figsize=(3, 3), reduction_method='pca',
                                          show=False)],
    ids=['an estimate', 'a figure'])
def test_a_warning_points_at_the_line_of_the_caller(call):
    found = caught(call)
    assert found and all(warning.filename == __file__ for warning in found)


def test_every_warning_of_the_package_finds_the_line_of_the_caller():
    fixed = [f'{path.name}:{node.lineno}' for path in pathlib.Path(nmi.__file__).parent.rglob('*.py')
             for node in ast.walk(ast.parse(path.read_text()))
             if isinstance(node, ast.Call) and ast.unparse(node.func) == 'warnings.warn'
             and 'stacklevel=user_stacklevel()' not in [f'{k.arg}={ast.unparse(k.value)}' for k in node.keywords]]
    assert not fixed


def test_a_message_that_repeats_within_a_call_is_shown_once_with_its_number():
    """Each of the three networks has the same small set of held-out rows."""
    found = [str(w.message) for w in caught(lambda: nmi.mi(X, Y, n_repeats=3, **FAST))]
    assert len(found) == len(set(found)) and any('times in this call' in text for text in found)


def test_several_calls_share_their_messages_in_a_block():
    def three_calls():
        for _ in range(3):
            nmi.mi(TIED, Y, **KSG)

    def in_a_block():
        with nmi.grouped_warnings():
            three_calls()
    ties = [sum('tie' in str(w.message) and 'shown once' not in str(w.message) for w in caught(call))
            for call in (three_calls, in_a_block)]
    assert ties == [3, 1]


@pytest.mark.parametrize('call_level, verbose, spoken', [('error', None, False), ('error', True, True),
                                                         ('info', None, True), ('info', False, False)])
def test_the_level_of_the_log(level, caplog, call_level, verbose, spoken):
    nmi.set_verbosity(call_level)
    caplog.clear()
    nmi.logger.addHandler(caplog.handler)
    try:
        nmi.mi(X, Y, lag=[0, 1], verbose=verbose, **KSG)
    finally:
        nmi.logger.removeHandler(caplog.handler)
    assert any(record.levelno == logging.INFO for record in caplog.records) == spoken


def test_an_unknown_level_is_refused_with_the_levels():
    with pytest.raises(ValueError, match="'warning', 'info' or 'debug'"):
        nmi.set_verbosity('loud')


def test_a_caller_can_catch_the_errors_of_the_library_under_one_name():
    """The two errors about the data are a ``ValueError`` of Python as well."""
    about_the_data = nmi.InsufficientDataError, nmi.DataShapeError
    assert all(issubclass(error, nmi.NeuralMIError) for error in (*about_the_data, nmi.TrainingError))
    assert all(issubclass(error, ValueError) for error in about_the_data)


def test_a_script_with_several_workers_needs_the_guard(tmp_path):
    """A worker imports the script again, so a call outside the guard would run again in each worker."""
    path = tmp_path / 'script.py'
    path.write_text("import numpy as np\nimport neural_mi as nmi\nx = np.random.default_rng(0).normal(size=(200, 2))\n"
                    "nmi.mi(x, x, n_repeats=2, n_workers=2, estimator=nmi.Estimator('ksg'), show_progress=False)\n")
    done = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300)
    assert done.returncode != 0 and "if __name__ == '__main__':" in done.stderr


def test_a_worker_that_cannot_find_a_function_of_the_caller_stops_the_call():
    """An interactive session has no script from which a worker could import the function."""
    session = ("import numpy as np, neural_mi as nmi\ndef smooth(curve): return curve\n"
               "x = np.random.default_rng(0).normal(size=(200, 2))\n"
               "nmi.mi(x, x, n_repeats=2, n_workers=2, training=nmi.Training(max_epochs=1), device='cpu',\n"
               "       evaluation=nmi.Evaluation(custom_smoothing_fn=smooth), show_progress=False)\n")
    done = subprocess.run([sys.executable, '-c', session], capture_output=True, text=True, timeout=300)
    assert done.returncode != 0 and 'none of them can import the function smooth' in done.stderr
