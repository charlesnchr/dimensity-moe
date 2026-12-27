"""Race many versions of a network on the phone. They share their weights, so each is sent as a patch of the first.

usage: python npu/choose.py ROUNDS NET...     files with the same weights. Prints their times, the best first
"""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import phone
from converse import differ, pointer

BATCH, HERE = 12, f"{phone.REMOTE}/race"


def race(nets, rounds=6, base=None, runs=15, settings="cores=765 new=1"):
    """Median time in us for each of `nets`. `base` is a file on the phone with the same content as the first."""
    phone.library()
    phone.wait_idle()
    phone.shell(f"rm -rf {HERE}; mkdir -p {HERE}")
    push = Path("build/npu/push")
    phone.adb("push", str(push / "race"), str(push / "patch"), f"{HERE}/", timeout=60)
    if base:
        phone.shell(f"cp {base} {HERE}/base")
    else:
        phone.adb("push", str(nets[0]), f"{HERE}/base", timeout=300)
    make, old, times = differ(), nets[0].read_bytes(), {}

    def difference(f):
        new = f.read_bytes()
        out = np.empty(len(new) + 4096, np.uint8)
        n = make(old, len(old), new, len(new), pointer(out))
        path = Path("build/npu/work") / f"{f.name}.patch"
        out[:n].tofile(path)
        return path

    try:
        for i in range(0, len(nets), BATCH - 1):
            some = [nets[0], *nets[max(i, 1) : i + BATCH - 1]]
            with ThreadPoolExecutor(4) as pool:
                patches = list(pool.map(difference, some))
            phone.adb("push", *map(str, patches), f"{HERE}/", timeout=300)
            names = " ".join(f.name for f in some)
            _, text = phone.shell(
                phone.held(f"cd {HERE} && chmod 700 race patch && for f in {names}; do cp base $f; done && LD_LIBRARY_PATH=../lib ./patch {names} && "
                f"{settings} LD_LIBRARY_PATH=../lib timeout 80 ./race {rounds} {runs} {names}; rm -f {names}"), 150
            )  # fmt: skip
            found = {m[0]: int(m[1]) for m in re.findall(r"^(\S+): median (\d+)", text, re.MULTILINE)}
            if len(found) != len(set(names.split())):
                raise RuntimeError(text[-500:])
            for f in some:  # Against the first network, which runs in every batch.
                times.setdefault(f, []).append(found[f.name] - found[nets[0].name])
            times.setdefault("first", []).append(found[nets[0].name])
            for p in patches:
                p.unlink()
    finally:
        phone.shell(f"rm -rf {HERE}")
    first = np.median(times.pop("first"))
    return {f: first + np.mean(t) for f, t in times.items()}


if __name__ == "__main__":
    for f, t in sorted(race([Path(a) for a in sys.argv[2:]], int(sys.argv[1])).items(), key=lambda x: x[1]):
        print(f"{t:7.0f} us  {f.name}")
