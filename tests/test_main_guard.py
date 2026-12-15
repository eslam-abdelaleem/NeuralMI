# tests/test_main_guard.py
"""A call with several workers in a script without the ``__main__`` guard stops with the guard.

A worker of a ``spawn`` pool imports the script that launched it again, so a call at the top level of the script
would run again in every worker and never return. Each test runs a script in a process of its own.
"""
import subprocess
import sys
import textwrap

CALL = """\
import numpy as np
import neural_mi as nmi
x = np.random.default_rng(0).normal(size=(200, 2))
nmi.mi(x, x, n_repeats=2, n_workers=2, estimator=nmi.Estimator('ksg'), show_progress=False)
print('returned')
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


def test_a_script_with_the_guard_runs(tmp_path):
    done = _run(tmp_path, "if __name__ == '__main__':\n" + textwrap.indent(CALL, '    '))
    assert done.returncode == 0 and 'returned' in done.stdout
