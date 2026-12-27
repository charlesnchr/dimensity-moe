"""Run 40 expert layers in one submission, with the NPU choosing, against the CPU choosing layer by layer.

usage: python npu/chain.py [LAYERS]...

LAYERS defaults to 0, 4 and 40. 0 is the CPU's version: 40 layers, one submission each. The phone compiles
the networks, because only it has the vector unit's kernels. This machine repairs their INT4 weights with
rebind.py, runs them on an idle phone, then recomputes every layer in float64.
"""

import functools
import sys
from pathlib import Path

import numpy as np
import phone
from rebind import rebind
from selection import mix, unpack4

HIDDEN, INNER, BANK, CHOSEN, TILE = 2048, 512, 48, 6, 512 << 10
UP, DOWN = 0.005, 0.01
SHAPES = (INNER, HIDDEN), (INNER, HIDDEN), (HIDDEN, INNER)
TIE = 0.003  # Scores closer than this may swap places in FP16.
WORK = Path("build/npu/chain")


def noise(seed, n, scale):
    """The numbers chain.cpp makes, rounded to FP16 as it stores them."""
    first = seed << 40
    raw = mix(np.arange(first, first + n, dtype=np.uint64)) % np.uint64(2001)
    return ((raw.astype(np.int64) - 1000) / scale).astype(np.float16).astype(np.float64)


@functools.lru_cache(None)
def router(layer):
    return noise(layer + 1, BANK * HIDDEN, 20000).reshape(BANK, HIDDEN)


@functools.lru_cache(None)
def expert(index):
    first = index * 3 * TILE // 8
    raw = mix(np.arange(first, first + 3 * TILE // 8, dtype=np.uint64)).tobytes()
    return [
        unpack4(raw[i * TILE : (i + 1) * TILE], *shape).astype(np.float64)
        for i, shape in enumerate(SHAPES)
    ]


def layer(x, index, pick=None):
    """Return the exact result of one layer, its choice, and how clear that choice was."""
    bounded = np.tanh(x)
    score = router(index) @ bounded
    order = np.argsort(-score, kind="stable")
    margin = score[order[CHOSEN - 1]] - score[order[CHOSEN]]
    use = order[:CHOSEN] if pick is None else pick
    share = np.exp(score[use] - score[use].max())
    total = np.zeros(HIDDEN)
    for weight, chosen in zip(share / share.sum(), use):
        gate, up, down = expert(int(chosen))
        a = gate @ bounded * UP
        total += down @ (weight * a / (1 + np.exp(-a)) * (up @ bounded * UP)) * DOWN
    return x + total, order[:CHOSEN], margin


def check(path):
    """Compare choices and final values. A different choice passes only if the scores nearly tie."""
    raw = Path(path).read_bytes()
    inputs, depth = np.frombuffer(raw, "<u4", 2)
    size = 2 * HIDDEN + 4 * depth * CHOSEN
    same, ties, wrong, errors = 0, 0, 0, []
    for r in range(inputs):
        at = 8 + r * size
        got = np.frombuffer(raw, "<f2", HIDDEN, at).astype(np.float64)
        picks = np.frombuffer(raw, "<i4", depth * CHOSEN, at + 2 * HIDDEN)
        x = noise(1000 + r, HIDDEN, 600)
        for index, pick in enumerate(picks.reshape(depth, CHOSEN)):
            if len(set(pick)) < CHOSEN or min(pick) < 0 or max(pick) >= BANK:
                raise ValueError(f"Input {r}, layer {index}: impossible choice {pick}")
            x, exact, margin = layer(x, index, pick)
            if set(pick) == set(exact):
                same += 1
            elif margin < TIE:
                ties += 1
            else:
                wrong += 1
        errors.append(np.linalg.norm(got - x) / np.linalg.norm(x))
    return same, ties, wrong, errors


def main(depths):
    here, networks = f"{phone.REMOTE}/t", WORK / "net"
    networks.mkdir(parents=True, exist_ok=True)

    def visit(files, commands, fetch):
        phone.wait_idle()
        phone.library()
        try:
            phone.adb("push", *map(str, files), here + "/")
            phone.shell(f"chmod 700 {here}/chain")
            for command in commands:
                phone.wait_idle()
                code, log = phone.shell(
                    f"cd {here} && LD_LIBRARY_PATH=../lib timeout 90 ./chain {command}",
                    timeout=120,
                )
                print(log, flush=True)
                if code:
                    raise RuntimeError(f"chain {command} ended with code {code}")
            for name in fetch:
                phone.adb("pull", f"{here}/{name}", str(networks))
        finally:
            phone.shell(f"rm -r {here}")

    # A short constant network has every program layout that a deeper one needs.
    donors = {n: min(n, 4) for n in depths}
    build = [f"make {n} raw{n}" for n in depths]
    build += [f"fixed {n} fixed{n}" for n in sorted(set(donors.values()))]
    visit(["build/npu/push/chain"], build, [b.split()[2] for b in build])
    for n, donor in donors.items():
        raw, fixed = (networks / k for k in (f"raw{n}", f"fixed{donor}"))
        (networks / f"net{n}").write_bytes(rebind(raw.read_bytes(), fixed.read_bytes()))
    # Go there and back, so that a drift in the phone's speed shows up.
    runs = [
        (n, turn) for turn, order in enumerate((depths, depths[::-1])) for n in order
    ]
    visit(
        ["build/npu/push/chain", *(networks / f"net{n}" for n in depths)],
        [f"run {n} net{n} out{n}.{turn}" for n, turn in runs],
        [f"out{n}.{turn}" for n, turn in runs],
    )
    bad = False
    for n, turn in runs:
        same, ties, wrong, errors = check(networks / f"out{n}.{turn}")
        print(
            f"out{n}.{turn}: {same} choices match, {ties} near ties, {wrong} wrong, "
            f"worst error {max(errors):.2g} against exact arithmetic"
        )
        bad |= wrong > 0 or max(errors) > 0.005
    return int(bad)


if __name__ == "__main__":
    sys.exit(main([int(a) for a in sys.argv[1:]] or [0, 4, 40]))
