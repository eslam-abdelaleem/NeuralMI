"""Whether the line "leaked semaphore objects" at the end of a script comes from how a pool of workers ends (a
scratch script of the audit). It runs no code of the library. A worker imports joblib, as a worker of the library
does, and the pool ends in one of two ways."""
import multiprocessing as mp
import sys


def init():
    import joblib  # noqa: F401


def work(i):
    import sklearn.neighbors  # noqa: F401
    return i


if __name__ == '__main__':
    way = sys.argv[1]
    pool = mp.get_context('spawn').Pool(4, initializer=init)
    if way == 'terminate':
        with pool:                       # leaving the block calls pool.terminate()
            print(way, sum(pool.map(work, range(8))))
    else:
        print(way, sum(pool.map(work, range(8))))
        pool.close(); pool.join()
