"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.

Fix: under `spawn` every child starts a fresh interpreter and re-imports this module.
Module-level code that creates a pool would run again inside each child (and try to
spawn grandchildren before bootstrapping finished). Only definitions stay at module
level; the work goes behind the `__main__` guard, which children skip because they
import the module as `__mp_main__`.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))
