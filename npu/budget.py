"""Work out the time per pass, and tokens per second, from what was measured.

usage: python npu/budget.py MISSES.json      (from misses.py --json)

Measured on the phone, in milliseconds, medians from results/npu/layer.txt and compact.txt unless marked.
"""

import json
import sys
from pathlib import Path

import numpy as np

LAYERS, ATTENTION, OUTPUTS, SLICE = 40, 10, 248320, 32768
DENSE = 30 * 45.8e6 + 10 * 39.4e6 + OUTPUTS * 2048  # weights that every pass reads
DRAFT_CPU = 13.99  # results/mali, per pass
DRAFT_NPU = 4.0  # estimate: 120 MiB of weights at the rate of the vocabulary slice, plus overhead
WAYS = {
    "INT4, one matrix core": {
        # One layer in one launch, by (tokens, experts), then the cost of new experts in it.
        "step": {(1, 6): 1.52, (2, 10): 1.92, (3, 12): 2.27, (4, 15): 2.60},
        "choose": 0.19,
        "head": 1.05,  # a slice of the vocabulary
        "flash": 0.71,  # one missing expert, when many are read at once
        "loaded": 80,  # experts that fit, per layer
        "expert": 1.5 * 1.048576,  # MB
        "bits": 4.0,  # of the dense weights
        "attention": 0,  # what each of the ten attention layers saves. Not measured.
        "turn": (
            1,
            1,
        ),  # all layers in turn against one again and again, at best and at worst. Not measured.
    },
    "below 4 bits, four cores": {
        "step": {(1, 6): 1.18, (2, 10): 1.52, (3, 12): 1.69, (4, 15): 1.91},
        "choose": 0,  # included above
        "head": 0.74,
        "flash": 0.43,
        "loaded": 152,
        "expert": 0.834 * 1.048576,
        "bits": 3.1,
        "attention": 0.33,  # full.txt: 0.37 with a cache of 1,024 tokens, 0.29 with 2,048
        "turn": (1, 1.09),  # full.txt: 40 layers took 74 ms, and 40 times 1.69 is 68
    },
}


def step(measured, tokens, experts):
    """Least squares plane through the measured steps: launch, then a cost per token and per expert."""
    rows = np.array([[1, t, e] for t, e in measured])
    fit = np.linalg.lstsq(rows, np.array(list(measured.values())), rcond=None)[0]
    return float(fit @ [1, tokens, experts])


def main(path):
    data = json.loads(Path(path).read_text())
    passes = sum(v["passes"] for v in data["widths"].values())
    mean = lambda f: (
        sum(f(int(k), v) * v["passes"] for k, v in data["widths"].items()) / passes
    )
    tokens, experts = mean(lambda k, v: k), mean(lambda k, v: v["experts"])
    print(f"average pass: {tokens:.2f} tokens, {experts:.1f} experts a layer")
    for name, way in WAYS.items():
        layers = (
            LAYERS
            * (
                mean(lambda k, v, way=way: step(way["step"], k, v["experts"]))
                + way["choose"]
            )
            - ATTENTION * way["attention"]
        )
        best, worst = (layers * f for f in way["turn"])
        head = (way["head"] - 0.15) * OUTPUTS / SLICE + 0.15
        miss = data["misses"][f"recent/{way['loaded']}/all"]["per_pass"] * way["flash"]
        read = (DENSE * way["bits"] / 8 / 1e6) + LAYERS * experts * way["expert"]
        print(
            f"{name}: {LAYERS} layers {best:.0f} to {worst:.0f} ms, vocabulary {head:.1f}, missing experts {miss:.1f} "
            f"with {way['loaded']} loaded, weights read {read:.0f} MB"
        )
        for how, layers, draft, wait in (
            ("drafting on the NPU, reads hidden behind other work", best, DRAFT_NPU, 0),
            ("drafting on the CPU, nothing hidden", worst, DRAFT_CPU, miss),
        ):
            total = layers + head + draft + wait
            rates = " and ".join(f"{n / total * 1e3:.1f}" for n in (1.83, 2.25))
            print(f"  {total:4.0f} ms, {rates} tokens/s at 1.83 and 2.25 a pass: {how}")
    print("allowed for 38 tokens/s: 48 ms at 1.83 tokens a pass, 59 ms at 2.25")


if __name__ == "__main__":
    main(sys.argv[1])
