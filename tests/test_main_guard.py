# tests/test_main_guard.py
"""A call with several workers in a script without the ``__main__`` guard stops with the guard.

A worker of a ``spawn`` pool imports the script that launched it again, under the name ``'__mp_main__'``, so a call
that no condition on ``__name__`` keeps from it would run again in every worker and never return. A guard of another
form keeps the call from a worker as well, so its script runs. Each test runs a script in a process of its own.
"""
import subprocess
import sys
import textwrap

import pytest

CALL = """\
import numpy as np
import neural_mi as nmi
x = np.random.default_rng(0).normal(size=(200, 2))
result = nmi.mi(x, x, n_repeats=2, n_workers=2, estimator=nmi.Estimator('ksg'), show_progress=False)
print('returned', len(result.repeats))
"""


def _run(tmp_path, source):
    path = tmp_path / 'script.py'
    path.write_text(source)
    return subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300)


def test_a_script_without_the_guard_stops_with_the_guard(tmp_path):
    done = _run(tmp_path, CALL)
    assert done.returncode != 0 and 'returned' not in done.stdout
    assert ("n_workers=2 starts workers that import the script script.py again. Line 4 of the script calls the library "
            "outside an `if __name__ == '__main__':` block, so every worker would run that call again and the call "
            "would never return.") in done.stderr
    assert "if __name__ == '__main__':\n    result = nmi.mi(x, y, n_workers=2)" in done.stderr


# Guards that keep the call from a worker, which imports the script under the name '__mp_main__'.
GUARDS = {
    'the guard': "if __name__ == '__main__':\n    work()\n",
    'a guard that calls main()': "def main():\n    work()\nif __name__ == '__main__':\n    main()\n",
    'a guard with a second condition': "import sys\nif __name__ == '__main__' and not sys.flags.interactive:\n    work()\n",
    'a guard inside try': "try:\n    if __name__ == '__main__':\n        work()\nfinally:\n    pass\n",
    'the call under the else of the other condition': "if __name__ != '__main__':\n    pass\nelse:\n    work()\n",
}


@pytest.mark.parametrize('guard', list(GUARDS))
def test_a_script_whose_guard_keeps_the_call_from_a_worker_runs(tmp_path, guard):
    done = _run(tmp_path, "def work():\n" + textwrap.indent(CALL, '    ') + GUARDS[guard])
    assert done.returncode == 0 and 'returned 2' in done.stdout, done.stderr


def test_the_check_of_the_guard_closes_the_script_that_it_reads(tmp_path):
    """A call with workers reads the script for its guard. Python warns about a file that stays open when a filter
    asks for it."""
    path = tmp_path / 'script.py'
    path.write_text("from neural_mi.parallel import refuse_a_script_without_the_guard\n"
                    "if __name__ == '__main__':\n"
                    "    refuse_a_script_without_the_guard(2)\n"
                    "    print('returned')\n")
    done = subprocess.run([sys.executable, '-W', 'always::ResourceWarning', str(path)], capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    assert 'returned' in done.stdout
    assert 'unclosed file' not in done.stderr, done.stderr
