"""Repeat the three phone checks: edited instructions, real experts, and scaling.

usage: python npu/trial.py edit|experts|scaling
Each waits for an idle phone, then occupies it for a few seconds.
"""

import sys

import numpy as np
import phone
from expert import UNIT, expert, scaled_expert
from original import quantise, weights
from pack import pack4
from probe import build, code, dense
from rebind import rebind

SHAPES = (512, 2048), (512, 2048), (2048, 512)
TILE = 1 << 20  # The API sizes INT4 inputs at one byte per value. Half is unused.


def error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def expected(x, parts):
    gate, up, down = parts
    a = x @ gate.T
    return ((a / (1 + np.exp(-a))) * (x @ up.T)) @ down.T


def floats(raw, *shape):
    values = raw.view("<f2").astype(np.float32)
    return values.reshape(shape[0], -1)[:, : int(np.prod(shape[1:]))].reshape(shape)


def edit():
    """Change one constant in the machine code and predict the result."""
    x = np.random.default_rng(1).standard_normal((1, 64)).astype(np.float32)
    net = dense(weights=np.full((32, 64), 0.5))
    (at, words), *_ = code(net)
    where = at + 4 * words.index(0x13800)  # The uniform weight 0.5, as FP16.
    nets = {"original": net}
    for name, value in (("three", 3.0), ("minus_one", -1.0)):
        word = 0x10000 | int(np.float16(value).view(np.uint16))
        nets[name] = net[:where] + word.to_bytes(4, "little") + net[where + 4 :]
    results = phone.run(nets, x)
    for (name, (y, log)), scale in zip(results.items(), (0.5, 3, -1)):
        print(f"{name:10s} predicted {x.sum() * scale:8.3f}  NPU {y[0]:8.3f}")


def experts():
    """Run original Qwen4 experts in INT4 and compare with exact arithmetic."""
    random = np.random.default_rng(1)
    fill = [random.integers(-7, 8, s).astype(np.int8) for s in SHAPES]
    net = rebind(build(scaled_expert()), build(scaled_expert(weights=fill)))
    x = random.standard_normal((2, 2048)) * np.exp(random.standard_normal(2048) * 0.8)
    x = x.astype(np.float16).astype(np.float32)
    nets, inputs, wanted = {}, {}, {}
    for layer, index in ((0, 3), (12, 200), (25, 3), (39, 200)):
        full = weights(layer, index)
        small = [quantise(w) for w in full]
        parts = [x.astype("<f2").tobytes()]
        for q, s in small:
            parts += [pack4(q).ljust(TILE, b"\0"), (s / UNIT).astype("<f2").tobytes()]
        name = f"layer{layer}_expert{index}"
        nets[name], inputs[name] = net, b"".join(parts)
        wanted[name] = expected(x, [q * s for q, s in small]), expected(x, full)
    settings = ("SHARED=2 FLUSH=3 ONCE=2",)
    for name, (y, log) in phone.run(nets, inputs, repeats=100, env=settings).items():
        y = floats(y, 1, 2, 2048)[0]
        exact, full = wanted[name]
        print(
            f"{name}{log}\n  error {error(y, exact):.2g} against INT4 arithmetic, "
            f"{error(y, full):.3f} against the float expert"
        )


def scaling():
    """Time 6, 12 and 24 experts, two rows each, with weights bound once."""
    random = np.random.default_rng(0)
    banks = [
        [random.integers(-7, 8, s).astype(np.int8) for s in SHAPES] for _ in range(6)
    ]
    x = np.random.default_rng(5).standard_normal((2, 2048)).astype(np.float32) * 0.05
    data = x.astype("<f2").tobytes() + b"".join(
        pack4(w) for bank in banks for w in bank
    )
    nets = {
        f"experts{n}": rebind(
            build(expert(batch=2, fused=n, native=True)),
            build(expert(batch=2, fused=n, native=True, weights=(banks * 4)[:n])),
        )
        for n in (6, 12, 24)
    }
    settings = ("PACKED=1 SHARED=2 FLUSH=3 ONCE=2 FLIP=1",)
    results = phone.run(nets, dict.fromkeys(nets, data), repeats=300, env=settings)
    for name, (y, log) in results.items():
        n = int(name.removeprefix("experts"))
        y = floats(y, n, 2, 2048)
        worst = max(
            error(
                y[i], expected(-x, [w.astype(np.float32) * 0.05 for w in banks[i % 6]])
            )
            for i in range(n)
        )
        print(f"{name}{log}\n  worst error {worst:.2g} across {n} experts")


if __name__ == "__main__":
    checks = {"edit": edit, "experts": experts, "scaling": scaling}
    if len(sys.argv) != 2 or sys.argv[1] not in checks:
        raise SystemExit(__doc__)
    checks[sys.argv[1]]()
