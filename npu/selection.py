"""Compare ways to select 12 of 48 INT4 experts at run time and run them on the matrix unit.

usage: NDK=PATH python npu/selection.py [mix|lanes|gather|batch|kernel|graft|steer|address]...

Builds our vector-unit kernels and the 12-expert matrix program, runs selection.cpp on an idle
phone, then checks the last outputs of each method against exact arithmetic on this machine.
`mix` and `lanes` run no experts. They check our own arithmetic on the vector unit against the
phone's CPU, with scalar and with vector instructions.
"""

import os
import sys
from pathlib import Path

import kernel
import numpy as np
import phone
from expert import expert
from pack import row_groups
from probe import build
from rebind import rebind

TILE, EXPERTS, COUNT, SCALE = 512 << 10, 48, 12, 0.05
SHAPES = (512, 2048), (512, 2048), (2048, 512)
WORK = Path("build/npu/select")
KERNELS = "mix", "lanes", "select", "steer"
METHODS = "mix", "lanes", "gather", "address", "steer", "batch", "kernel", "graft"


def mix(i):
    """The random numbers selection.cpp fills the bank with."""
    i = np.asarray(i, np.uint64)
    with np.errstate(over="ignore"):
        z = (i + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ z >> np.uint64(30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ z >> np.uint64(27)) * np.uint64(0x94D049BB133111EB)
    return z ^ z >> np.uint64(31)


def unpack4(raw, rows, cols):
    """Undo pack.pack4: hardware tile order back to a signed matrix."""
    raw = np.frombuffer(raw, np.uint8)
    v = np.stack([raw & 15, raw >> 4], 1).reshape(-1).astype(np.int8)
    v = np.where(v > 7, v - 16, v).astype(np.int8)
    tiles = np.empty((rows // 8, cols // 64, 8, 64), np.int8)
    tiles[row_groups(rows)] = v.reshape(tiles.shape)
    return tiles.transpose(0, 2, 1, 3).reshape(rows, cols)


def expected(x, index):
    first = index * 3 * TILE // 8
    raw = mix(np.arange(first, first + 3 * TILE // 8, dtype=np.uint64)).tobytes()
    gate, up, down = (
        unpack4(raw[i * TILE : (i + 1) * TILE], *shape).astype(np.float64) * SCALE
        for i, shape in enumerate(SHAPES)
    )
    a = x @ gate.T
    return ((a / (1 + np.exp(-a))) * (x @ up.T)) @ down.T


def check(path):
    """Relative error of each expert's output against exact arithmetic."""
    raw = Path(path).read_bytes()
    pick = np.frombuffer(raw, "<i4", COUNT)
    values = np.frombuffer(raw, "<f2", offset=4 * COUNT).astype(np.float64)
    y = values[-COUNT * 4096 :].reshape(COUNT, 2, 2048)
    x = values[: -COUNT * 4096].reshape(COUNT, -1)[:, :4096].reshape(COUNT, 2, 2048)
    errors = []
    for k, index in enumerate(pick):
        want = expected(x[k], int(index))
        errors.append(np.linalg.norm(y[k] - want) / np.linalg.norm(want))
    return pick, np.array(errors)


def prepare(clang):
    WORK.mkdir(parents=True, exist_ok=True)
    if not kernel.LIBRARY.exists():
        kernel.LIBRARY.parent.mkdir(parents=True, exist_ok=True)
        source = f"/system_ext/lib64/{kernel.LIBRARY.name}"
        phone.adb("pull", source, str(kernel.LIBRARY))
    for name in KERNELS:
        (WORK / f"{name}.elf").write_bytes(kernel.build(clang, name))
    (WORK / "graft.bin").write_bytes(kernel.compile_c(clang, "graft"))
    (WORK / "argmax.bin").write_bytes(kernel.entry())
    random = np.random.default_rng(0)
    fill = [
        [random.integers(-7, 8, s).astype(np.int8) for s in SHAPES]
        for _ in range(COUNT)
    ]
    shape = {"batch": 2, "fused": COUNT, "native": True, "scales": (SCALE,) * 3}
    net = rebind(build(expert(**shape)), build(expert(**shape, weights=fill)))
    (WORK / "experts12.net").write_bytes(net)


def main(methods):
    bin = "toolchains/llvm/prebuilt/linux-x86_64/bin"
    prepare(Path(os.environ["NDK"]) / bin / "clang")
    here = f"{phone.REMOTE}/t"
    phone.library()
    phone.wait_idle()
    phone.shell(f"mkdir -p {here}")
    files = [WORK / n for n in ("experts12.net", "graft.bin", "argmax.bin")]
    files += [WORK / f"{k}.elf" for k in KERNELS]
    phone.adb("push", "build/npu/push/selection", *map(str, files), here + "/")
    failed = False
    try:
        for method in methods:
            phone.wait_idle()
            code, log = phone.shell(
                f"cd {here} && chmod 700 selection && LD_LIBRARY_PATH=../lib timeout 50 "
                f"./selection {method}",
                timeout=70,
            )
            print(log)
            if code:
                print(f"{method} failed with exit code {code}")
                failed = True
                continue
            if method in ("mix", "lanes"):
                continue
            phone.adb("pull", f"{here}/{method}.out", str(WORK))
            pick, errors = check(WORK / f"{method}.out")
            print(f"         experts {pick.tolist()}")
            print(f"         worst error {errors.max():.2g} against exact arithmetic")
            failed |= errors.max() > 0.002
    finally:
        phone.shell(f"rm -r {here}")
    return int(failed)


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(METHODS)
    if set(wanted) - set(METHODS):
        raise SystemExit(__doc__)
    sys.exit(main(wanted))
