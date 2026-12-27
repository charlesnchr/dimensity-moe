"""The loops in npu/host/*.c, built when they are first needed."""

import ctypes
import functools
import os
import subprocess
from pathlib import Path

import numpy as np

SOURCES, BUILT = (
    Path(__file__).parent / "host",
    Path(__file__).parents[1] / "build/npu/host",
)
# No -ffast-math: it would change which way a tie rounds.
FLAGS = ["-O3", "-march=native", "-fopenmp", "-fno-math-errno", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-shared", "-fPIC"]


@functools.lru_cache(None)
def library(name):
    source, built = SOURCES / f"{name}.c", BUILT / f"{name}.so"
    if not built.exists() or built.stat().st_mtime < source.stat().st_mtime:
        BUILT.mkdir(parents=True, exist_ok=True)
        mine = built.with_suffix(
            f".{os.getpid()}"
        )  # Several processes may build it at once.
        subprocess.run(["gcc", *FLAGS, source, "-o", mine, "-lm"], check=True)
        mine.rename(built)
    return ctypes.CDLL(str(built))


def pointer(a):
    return np.ascontiguousarray(a).ctypes.data_as(ctypes.c_void_p)
