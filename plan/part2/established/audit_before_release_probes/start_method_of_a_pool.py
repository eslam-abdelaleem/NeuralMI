"""What a pool of spawned workers does to the start method of the process and to TMPDIR (step F-68). Each case runs in
a fresh process. `kind` is 'library' for the worker_pool of the library and 'plain' for a pool of the standard library
with a spawn context. `choice` is the start method that the script sets before the pool, or 'none'. The last column says
what a later multiprocessing.set_start_method('fork') of the script does. It tells something in the lines without a
choice alone, because a second choice is always refused.

Run it with the interpreter to test, with the repository first on PYTHONPATH. The output on macOS on 25 Dec 2026:

3.11.13 darwin
plain   | choice none       | before None       | after spawn      | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
plain   | choice fork       | before fork       | after fork       | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
plain   | choice forkserver | before forkserver | after forkserver | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
plain   | choice spawn      | before spawn      | after spawn      | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice none       | before None       | after spawn      | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice fork       | before fork       | after fork       | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice forkserver | before forkserver | after forkserver | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice spawn      | before spawn      | after spawn      | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set

3.13.18 darwin
plain   | choice none       | before None       | after None       | TMPDIR kept True | a later set_start_method("fork") is accepted
plain   | choice fork       | before fork       | after fork       | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
plain   | choice forkserver | before forkserver | after forkserver | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
plain   | choice spawn      | before spawn      | after spawn      | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice none       | before None       | after None       | TMPDIR kept True | a later set_start_method("fork") is accepted
library | choice fork       | before fork       | after fork       | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice forkserver | before forkserver | after forkserver | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
library | choice spawn      | before spawn      | after spawn      | TMPDIR kept True | a later set_start_method("fork") raises RuntimeError: context has already been set
"""
import subprocess
import sys

CHILD = r'''
import multiprocessing, os, sys
kind, choice = sys.argv[1], sys.argv[2]
if __name__ == '__main__':
    if choice != 'none':
        multiprocessing.set_start_method(choice)
    before = (multiprocessing.get_start_method(allow_none=True), os.environ.get('TMPDIR'))
    if kind == 'library':
        from neural_mi.parallel import worker_pool
        pool = worker_pool(1)
    else:
        pool = multiprocessing.get_context('spawn').Pool(1)
    with pool:
        assert pool.map(abs, [-1]) == [1]
    after = (multiprocessing.get_start_method(allow_none=True), os.environ.get('TMPDIR'))
    try:
        multiprocessing.set_start_method('fork')
        later = 'a later set_start_method("fork") is accepted'
    except RuntimeError as e:
        later = f'a later set_start_method("fork") raises RuntimeError: {e}'
    print(f"{kind:<8}| choice {choice:<11}| before {before[0]!s:<11}| after {after[0]!s:<11}| TMPDIR kept {before[1] == after[1]} | {later}")
'''
print(sys.version.split()[0], sys.platform)
for kind in ('plain', 'library'):
    for choice in ('none', 'fork', 'forkserver', 'spawn'):
        done = subprocess.run([sys.executable, '-c', CHILD, kind, choice], capture_output=True, text=True, timeout=180)
        print(done.stdout.strip().splitlines()[-1] if done.stdout.strip() else 'NO OUTPUT ' + done.stderr[-300:])
