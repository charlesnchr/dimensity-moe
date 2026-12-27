"""Forty layers and all the experts that fit, in memory at once.

usage: python npu/full.py memory LAYERS EXPERTS [PASSES [FLOOR]]

Only layer 20 has been converted, so every layer is a copy of it with a bank of its own. The places of a bank hold
layer 20's 48 experts in an order that differs from bank to bank. A wrong address would therefore read another expert
and give a wrong result. Run `python npu/compact.py choose step:12,3` first. It compiles the network used here.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import compact
import layer as exact
import layer_trial as trial
import numpy as np

PART, TOKENS, SLOTS, CHECKS = "step:12", 3, 12, 2


def arrange(layers, places, built, checks=CHECKS, seed=0):
    """Which expert lies in each place of each layer, and the places that each check reads.

    The last places are the experts `built` that were compiled into the network.
    """
    random = np.random.default_rng(seed)
    free = places - len(built)
    order = lambda: np.concatenate(
        [random.permutation(48) for _ in range(-(-free // 48))]
    )
    source = np.stack([[*order()[:free], *built] for _ in range(layers)])
    pick = np.stack(
        [
            [random.permutation(places)[:SLOTS] for _ in range(layers)]
            for _ in range(checks)
        ]
    )
    return source, pick


def wanted(experts):
    """The residual that a step should give with these experts, up to the next layer's router."""
    trial.switch(compact.FOLDER)
    end = compact.expected(trial.tagged(PART, TOKENS), TOKENS, experts)
    after = trial.trace(
        [e.reshape(4, -1) for e in end], trial.weight, trial.routed, trial.loaded()
    )
    return trial.stack(after, "r2")


def memory(layers, places, passes=20, floor=900):
    trial.switch(compact.FOLDER)
    tag, use = trial.tagged(PART, TOKENS), trial.loaded()
    built = [use.index(e) for e in compact.wanted(PART, TOKENS)]
    source, pick = arrange(layers, places, built)
    fill = compact.FOLDER / f"{tag}.fill"
    np.concatenate([[layers, places, CHECKS], source.ravel(), pick.ravel()]).astype(
        "<u4"
    ).tofile(fill)
    chosen = [
        [use[source[n, p]] for p in pick[c, n]]
        for c in range(CHECKS)
        for n in range(layers)
    ]
    trial.OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        want = pool.map(wanted, chosen)  # Runs while the phone works.
        trial.visit(
            [Path("build/npu/push/full"), fill],
            [f"{tag}.choose {tag}.swap {tag}.choice {fill.name} {passes} {floor}"],
            [f"{tag}.next_r2.out"],
            trial.OUT,
            program="full",
        )
        got = np.fromfile(trial.OUT / f"{tag}.next_r2.out", "<f2")
        got = got.reshape(len(chosen), TOKENS, -1).astype(np.float64)
        worst = [
            max(exact.compare(a, b) for a, b in zip(mine, true))
            for mine, true in zip(got, want)
        ]
    inside = (pick >= places - SLOTS).sum()
    print(f"   {inside} of {pick.size} picks were experts compiled into a network")
    print(
        f"   {len(chosen)} random choices of {SLOTS}, {CHECKS} in each of {layers} layers: worst error {max(worst):.5f}"
    )


if __name__ == "__main__":
    if sys.argv[1:2] != ["memory"]:
        raise SystemExit(__doc__)
    memory(*map(int, sys.argv[2:]))
