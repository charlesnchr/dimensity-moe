"""One complete Qwen4 layer from the original weights, computed exactly in float64.

usage: python npu/layer.py fetch     download layer 20 of the original checkpoint, 1.7 GB
       python npu/layer.py           compare this reference with the engine's states from capture.py

This is the reference for the NPU version. It covers a DeltaNet layer: hyper-connection mix, DeltaNet,
hyper-connection mix, router, chosen experts, shared expert. Layers 3, 7, 11... use attention instead.
"""

import functools
import json
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from original import BASE, fetch

WEIGHTS = Path("build/npu/layer/weights")
STATES = Path("build/npu/routes/states.bin")
H, STREAMS, HEADS_K, HEADS_V, DIM = 2048, 4, 16, 32, 128
CONV = 2 * HEADS_K * DIM + HEADS_V * DIM
EPS = 1e-6
SHAPES = {
    "input_mix_weight_down": (256, STREAMS * H),
    "input_mix_weight_up": (STREAMS * H, 256),
    "block_inject_weight": (STREAMS, STREAMS * H),
    "hc_norm": (STREAMS, H),
    "in_proj_qkv": (CONV, H),
    "in_proj_z": (HEADS_V * DIM, H),
    "in_proj_a": (HEADS_V, H),
    "in_proj_b": (HEADS_V, H),
    "conv1d": (CONV, 4),
    "out_proj": (H, HEADS_V * DIM),
    "gate": (256, H),
    "gate_proj": (512, H),
    "up_proj": (512, H),
    "down_proj": (H, 512),
    "shared_expert_gate": (1, H),
}


def download(index=20, piece=128 << 20):
    """Fetch every tensor of one layer. The two expert tensors arrive in pieces of 128 MiB."""
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    listing = subprocess.run(
        ["curl", "-sfL", BASE + "model.safetensors.index.json"],
        capture_output=True,
        check=True,
        timeout=120,
    )
    prefix = f"model.language_model.layers.{index}."
    where = {
        k: v
        for k, v in json.loads(listing.stdout)["weight_map"].items()
        if k.startswith(prefix)
    }
    jobs = []
    for shard in sorted(set(where.values())):
        size = struct.unpack("<Q", fetch(shard, 0, 7))[0]
        head = json.loads(fetch(shard, 8, 7 + size))
        for key in (k for k, v in where.items() if v == shard):
            a, b = (8 + size + n for n in head[key]["data_offsets"])
            for i, at in enumerate(range(a, b, piece)):
                name = key.removeprefix(prefix) + (f".{i:02d}" if b - a > piece else "")
                jobs.append((shard, at, min(b, at + piece) - 1, WEIGHTS / name))

    def get(job):
        shard, a, b, path = job
        if not path.exists() or path.stat().st_size != b - a + 1:
            subprocess.run(
                [
                    "curl",
                    "-sfL",
                    "--retry",
                    "5",
                    "-r",
                    f"{a}-{b}",
                    "-o",
                    path,
                    BASE + shard,
                ],
                check=True,
                timeout=1200,
            )
        if path.stat().st_size != b - a + 1:
            raise ValueError(f"Short read of {path.name}")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, jobs))


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


@functools.lru_cache(None)
def weight(name):
    """A weight of layer 20, named as in the checkpoint without the layer prefix."""
    path = WEIGHTS / name
    if not path.exists():
        path = WEIGHTS / f"{name}.weight"
    key = name.split(".")[-1]
    return bf16(path.read_bytes()).reshape(SHAPES.get(key, (-1,))).astype(np.float64)


@functools.lru_cache(None)
def expert(index):
    """Gate, up and down of one routed expert."""

    def part(name, rows, cols):
        size, chunk = 2 * rows * cols, 128 << 20
        with open(
            WEIGHTS / f"mlp.experts.{name}.{index * size // chunk:02d}", "rb"
        ) as f:
            f.seek(index * size % chunk)
            return bf16(f.read(size)).reshape(rows, cols).astype(np.float64)

    both = part("gate_up_proj", 1024, H)
    return both[:512], both[512:], part("down_proj", H, 512)


def sigmoid(x):
    return 0.5 * (1 + np.tanh(x / 2))


def silu(x):
    return x * sigmoid(x)


def rms(x, gain):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * gain


def mix(residual, block, w=weight):
    """Hyper-connection: gate the four streams, average them, and find each stream's share of the result."""
    x = rms(residual, 1 + w(f"{block}.hc_norm")).reshape(-1)
    low = silu(w(f"{block}.input_mix_weight_down") @ x / STREAMS)
    gate = sigmoid(w(f"{block}.input_mix_weight_up") @ low)
    share = 2 * sigmoid(w(f"{block}.block_inject_weight") @ x / STREAMS)
    return (x * gate).reshape(STREAMS, H).mean(0), share


def deltanet(x, state, history, w=weight):
    """One token. `state` is [head, value, key]. `history` holds the three inputs before this one."""
    y, state, history = recur(x, w("linear_attn.in_proj_qkv") @ x, state, history, w)
    return (
        w("linear_attn.out_proj") @ (y * sigmoid(w("linear_attn.in_proj_z") @ x)),
        state,
        history,
    )


def recur(x, flat, state, history, w=weight, inner=None):
    """The convolution, the state update and the read, up to the norm. `inner` receives what an update needs."""
    kernel = w("linear_attn.conv1d")
    mixed = silu((kernel[:, :3] * history).sum(1) + kernel[:, 3] * flat)
    history = np.concatenate([history[:, 1:], flat[:, None]], 1)
    q, k, v = np.split(mixed, [HEADS_K * DIM, 2 * HEADS_K * DIM])
    unit = lambda a: a / np.sqrt((a * a).sum(-1, keepdims=True) + EPS)
    q, k = (
        np.repeat(unit(a.reshape(HEADS_K, DIM)), HEADS_V // HEADS_K, 0) for a in (q, k)
    )
    beta = sigmoid(w("linear_attn.in_proj_b") @ x)
    rate = 0.5 * np.exp(w("linear_attn.A_log"))
    rate = rate * np.logaddexp(
        0, w("linear_attn.in_proj_a") @ x + w("linear_attn.dt_bias")
    )
    faded = state * np.exp(-2 * rate)[:, None, None]
    update = (v.reshape(HEADS_V, DIM) - np.einsum("hij,hj->hi", faded, k)) * beta[
        :, None
    ]
    state = advance(state, update, k, rate)
    if inner is not None:
        inner.update(update=update, key=k, rate=rate)
    y = np.einsum("hij,hj->hi", state, q) / np.sqrt(DIM)
    return rms(y, w("linear_attn.norm")).reshape(-1), state, history


def advance(state, update, key, rate):
    """The state after one token. This is the part that the CPU does."""
    return (
        state
        + state * np.expm1(-2 * rate)[:, None, None]
        + update[:, :, None] * key[:, None]
    )


def experts(x, chosen=None, count=6, w=weight, routed=expert, allowed=None):
    """Router, the chosen experts and the shared expert. Shares are normalised over the chosen ones."""
    score = w("mlp.gate") @ x
    order = np.argsort(-score, kind="stable")
    if allowed is not None:
        order = order[np.isin(order, allowed)]
    pick = order[:count] if chosen is None else np.asarray(chosen)
    share = np.exp(score[pick] - score[pick].max())
    total = np.zeros(H)
    for p, e in zip(share / share.sum(), pick):
        gate, up, down = routed(int(e))
        total += p * (down @ (silu(gate @ x) * (up @ x)))
    gate, up, down = (w(f"mlp.shared_expert.{n}_proj") for n in ("gate", "up", "down"))
    total += sigmoid(w("mlp.shared_expert_gate") @ x) * (
        down @ (silu(gate @ x) * (up @ x))
    )
    return total, order[:count], score


def layer(residual, state, history, chosen=None, count=6, w=weight, routed=expert):
    x, share = mix(residual, "attn_hyper_connection", w)
    out, state, history = deltanet(x, state, history, w)
    residual = residual + share[:, None] * out
    x, share = mix(residual, "mlp_hyper_connection", w)
    out, pick, score = experts(x, chosen, count, w, routed)
    return residual + share[:, None] * out, state, history, pick, score


def recorded(index=20, path=STATES):
    """Real inputs of a layer for eight tokens in a row: [(before, after)], each (residual, state, history)."""
    raw, at, rows = path.read_bytes(), 0, []
    while at < len(raw):
        number, after, m, n = np.frombuffer(raw, "<i4", 4, at)
        data = np.frombuffer(raw, "<f4", 8192 + m + n, at + 16)
        at += 16 + 4 * len(data)
        if number == index:
            parts = (
                data[:8192].reshape(STREAMS, H),
                data[8192 : 8192 + m].reshape(HEADS_V, DIM, DIM),
                data[8192 + m :].reshape(CONV, 3),
            )
            if after:
                rows[-1] = (rows[-1], parts)
            else:
                rows.append(parts)
    return rows


def compare(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        sys.exit(download())
    for t, (before, after) in enumerate(recorded()):
        residual, state, history, pick, score = layer(
            *(p.astype(np.float64) for p in before)
        )
        moved, real = residual - before[0], after[0] - before[0]
        cosine = (moved * real).sum() / np.linalg.norm(moved) / np.linalg.norm(real)
        print(
            json.dumps(
                {
                    "token": t,
                    "residual_error": round(compare(residual, after[0]), 4),
                    "change_cosine": round(float(cosine), 4),
                    "state_error": round(compare(state, after[1]), 4),
                    "history_error": round(compare(history, after[2]), 4),
                    "largest_input": round(float(np.abs(before[0]).max()), 1),
                    "experts": pick.tolist(),
                }
            )
        )
