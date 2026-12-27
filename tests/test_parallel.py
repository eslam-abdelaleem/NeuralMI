# tests/test_parallel.py
"""Tests for the lists of tasks: run_tasks (neural_mi/analysis/runner.py) and the workers of worker_pool
(neural_mi/parallel.py)."""
import multiprocessing
import os
import subprocess
import sys

import pytest
import torch

from neural_mi.analysis.runner import run_tasks, workers_for
from neural_mi.parallel import worker_pool


def _square(x: int) -> int:
    """Module-level (picklable) function for the n_workers>1 spawn path."""
    return x * x


def _threads(_) -> int:
    return torch.get_num_threads()


def _process(_) -> tuple:
    from neural_mi.parallel import in_worker, process_threads
    return in_worker(), process_threads(), torch.get_num_threads()


def _inner_workers(n: int) -> int:
    """The workers that a list of n tasks inside this task would get, when the call asks for 4."""
    return workers_for(n, 4)


class TestRunTasks:
    """run_tasks gives the same results in sequence and across a pool. Only the outermost list with more than one
    task gets the workers."""

    def test_empty_tasks_returns_empty_list(self):
        assert run_tasks([], _square, n_workers=4) == []

    def test_parallel_path_matches_sequential_path(self):
        tasks = list(range(8))
        sequential = run_tasks(tasks, _square, n_workers=1, show_progress=False)
        parallel = run_tasks(tasks, _square, n_workers=4, show_progress=False)
        assert sequential == parallel == [t * t for t in tasks]

    def test_the_outermost_list_gets_the_workers(self):
        assert workers_for(1, 4) == 1
        assert workers_for(3, 4) == 3
        assert workers_for(8, 4) == 4

    def test_a_list_inside_a_task_runs_in_sequence(self):
        assert run_tasks([5, 5], _inner_workers, n_workers=1, show_progress=False) == [1, 1]
        assert run_tasks([5, 5], _inner_workers, n_workers=2, show_progress=False) == [1, 1]
        # A list of one task leaves the workers to the list inside its task.
        assert run_tasks([5], _inner_workers, n_workers=4, show_progress=False) == [4]


class TestWorkerThreads:
    """Workers that each started PyTorch's full thread pool would oversubscribe the cores."""

    def test_each_worker_gets_its_share_of_the_cores(self, monkeypatch):
        monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
        with worker_pool(2) as pool:
            assert set(pool.map(_threads, range(4))) == {max(1, os.cpu_count() // 2)}

    def test_threads_set_by_the_user_are_kept(self, monkeypatch):
        monkeypatch.setenv('OMP_NUM_THREADS', '3')
        monkeypatch.delenv('MKL_NUM_THREADS', raising=False)      # set to 1 in xdist workers (conftest.py)
        with worker_pool(2) as pool:
            assert set(pool.map(_threads, range(4))) == {3}


def test_a_worker_knows_that_it_is_one_and_uses_its_share_of_the_cores():
    """A worker of worker_pool gets its share of the cores, and the KSG search uses that share. Any other process
    is no worker, and the search uses the threads of a call that runs alone (threads_per_worker(1))."""
    from neural_mi import parallel
    with worker_pool(2) as pool:
        inside = pool.map(_process, [0, 1])
    assert all(flag and threads == share for flag, threads, share in inside)
    assert not parallel.in_worker()
    assert parallel.process_threads() == parallel.threads_per_worker(1)


# The start method that the script of the test below chooses before it opens a pool. It chooses none, or one other
# than spawn where the platform has one.
_CHOICES = [None] + [method for method in multiprocessing.get_all_start_methods() if method != 'spawn'][:1]


@pytest.mark.parametrize('choice', _CHOICES)
def test_a_pool_leaves_the_start_method_and_the_temporary_folder_of_the_process(choice):
    """A pool opens its own spawn context and sets no TMPDIR. A start method that the script chose before the pool
    stays. A script that chose none has none after the pool or has the default of the platform, because the standard
    library of Python 3.11 and of Python 3.12 fixes that default when a process starts a spawned worker. The pool
    opens in a fresh process, so that no earlier pool of the tests can hide such a change."""
    import subprocess
    import sys
    code = ("import multiprocessing, os, sys\n"
            "from neural_mi.parallel import worker_pool\n"
            "if __name__ == '__main__':\n"
            "    if sys.argv[1] != 'None':\n"
            "        multiprocessing.set_start_method(sys.argv[1])\n"
            "    folder = os.environ.get('TMPDIR')\n"
            "    with worker_pool(1) as pool:\n"
            "        assert pool.map(abs, [-1]) == [1]\n"
            "    print(multiprocessing.get_start_method(allow_none=True), os.environ.get('TMPDIR') == folder)\n")
    done = subprocess.run([sys.executable, '-c', code, str(choice)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    method, same_folder = done.stdout.split()[-2:]
    left = {choice} if choice else {'None', multiprocessing.get_all_start_methods()[0]}
    assert method in left and same_folder == 'True', done.stdout + done.stderr


class TestTheValuesOfAList:
    """The trainings of every value of a list of lags or of windows go to the runner in one list, with the workers
    of the call, as the trainings of every pair of channels do. The test counts the pools that a call opens."""

    @staticmethod
    def _pools(monkeypatch):
        import neural_mi.analysis.runner as runner
        opened, pool = [], runner.worker_pool

        def counting(n_workers):
            opened.append(n_workers)
            return pool(n_workers)

        monkeypatch.setattr(runner, 'worker_pool', counting)
        return opened

    @staticmethod
    def _call(**more):
        import warnings
        import numpy as np
        import neural_mi as nmi
        rng = np.random.default_rng(9)
        x = rng.standard_normal((600, 2))
        y = 0.6 * x + 0.8 * rng.standard_normal((600, 2))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return nmi.mi(x, y, training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2),
                          device='cpu', show_progress=False, seed=0, **more)

    def test_a_list_of_three_lags_opens_one_pool_of_three_workers(self, monkeypatch):
        opened = self._pools(monkeypatch)
        self._call(window_size=2, lag=[0, 1, 2], n_workers=3)
        assert opened == [3]

    def test_a_ladder_in_a_list_of_two_windows_trains_in_one_pool_of_the_call(self, monkeypatch):
        """The 3 networks of each ladder of 2 windows train in one pool of 4 workers."""
        import neural_mi as nmi
        opened = self._pools(monkeypatch)
        self._call(window_size=[2, 3], rigorous=nmi.Rigorous(n_chunks=range(1, 3)), n_workers=4)
        assert opened == [4]

    def test_the_trials_of_a_list_of_two_windows_train_in_one_pool_of_the_call(self, monkeypatch):
        """The 2 observed networks train in one pool of 2 workers and the 12 trials in one pool of 4."""
        import neural_mi as nmi
        opened = self._pools(monkeypatch)
        self._call(window_size=[2, 3], permutation=nmi.Permutation(n_permutations=6), n_workers=4)
        assert opened == [2, 4]

    def test_a_seeded_list_of_windows_gives_the_numbers_of_one_worker(self):
        import numpy as np
        alone = self._call(window_size=[2, 3], n_repeats=2, n_workers=1)
        together = self._call(window_size=[2, 3], n_repeats=2, n_workers=4)
        np.testing.assert_allclose(together.repeats['estimate'], alone.repeats['estimate'], rtol=1e-5)


@pytest.mark.parametrize('n_workers, shows', [(1, True), (2, False)])
def test_a_training_shows_its_bar_only_in_the_process_of_the_call(capfd, n_workers, shows):
    """The workers of a pool write to one line of the terminal. A call with several workers shows the bar of its list
    there and no bar of a training. A call with one worker shows both."""
    import warnings
    import numpy as np
    import neural_mi as nmi
    x = np.random.default_rng(0).standard_normal((200, 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, x, n_repeats=2, n_workers=n_workers, training=nmi.Training(max_epochs=2), seed=0,
                        model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu', show_progress=True, verbose=False)
    written = capfd.readouterr().err
    assert 'MI: 100%' in written and ('Training:' in written) is shows
    assert result.settings['show_progress'] is True and len(result.repeats) == 2


_TRAINED_CALLS = """\
import numpy as np
import neural_mi as nmi

if __name__ == '__main__':
    x = np.random.default_rng(0).normal(size=(200, 2))
    for seed in (0, 1):
        result = nmi.mi(x, x, n_repeats=2, n_workers=2, training=nmi.Training(max_epochs=1),
                        model=nmi.Model(hidden_dim=8, embedding_dim=2), seed=seed, device='cpu', show_progress=False)
        print('returned', len(result.repeats), flush=True)
"""

# Each worker opens a progress bar, as a training does, and then sleeps for 600 s. One task raises, or the script
# interrupts itself once every task runs.
_TASKS_THAT_DO_NOT_END = """\
import os
import signal
import sys
import threading
import time

from tqdm.auto import tqdm

from neural_mi.analysis.runner import run_tasks

HOW, FOLDER = sys.argv[1:]


def running():
    return len([name for name in os.listdir(FOLDER) if name.startswith('task')])


def work(number):
    for _ in tqdm(range(1), disable=True):
        pass
    open(os.path.join(FOLDER, f'task{number}'), 'w').close()
    if HOW == 'error' and number == 0:
        while running() < 3:
            time.sleep(0.05)
        raise KeyError('the task that raises')
    time.sleep(600)


def interrupt():
    while running() < 3:
        time.sleep(0.05)
    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)


if __name__ == '__main__':
    if HOW == 'interrupt':
        # A process that a shell starts in the background ignores this signal.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        threading.Thread(target=interrupt).start()
    try:
        run_tasks([0, 1, 2], work, n_workers=3, show_progress=False)
    except (KeyError, KeyboardInterrupt) as error:
        print('caught', type(error).__name__, flush=True)
"""


def _script(tmp_path, source, *arguments):
    path = tmp_path / 'script.py'
    path.write_text(source)
    return subprocess.run([sys.executable, str(path), *arguments], capture_output=True, text=True, timeout=300)


class TestTheEndOfAPool:
    """Python reports a semaphore that a process leaves behind when the script ends. The default lock of a progress bar
    is such a semaphore, and a pool stops its workers without letting them release it."""

    def test_a_script_with_workers_ends_without_a_leaked_semaphore(self, tmp_path):
        done = _script(tmp_path, _TRAINED_CALLS)
        assert done.returncode == 0, done.stderr
        assert done.stdout.count('returned 2') == 2
        assert 'leaked semaphore' not in done.stderr, done.stderr

    @pytest.mark.skipif(sys.platform == 'win32', reason='the script interrupts itself with a signal of POSIX')
    @pytest.mark.parametrize('how, error', [('error', 'KeyError'), ('interrupt', 'KeyboardInterrupt')])
    def test_a_call_that_stops_early_stops_its_workers_and_leaves_no_semaphore(self, tmp_path, how, error):
        """The other tasks sleep for 600 s, so the script ends in time only when their workers are stopped."""
        done = _script(tmp_path, _TASKS_THAT_DO_NOT_END, how, str(tmp_path))
        assert done.returncode == 0, done.stderr
        assert f'caught {error}' in done.stdout
        assert 'leaked semaphore' not in done.stderr, done.stderr
