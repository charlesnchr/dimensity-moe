"""Fetch single experts from the original Qwen4 checkpoint and quantise them to INT4."""

import json
import struct
import subprocess
from pathlib import Path

import numpy as np

BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
CACHE = Path("build/npu/original")
PARTS = {"gate_up_proj": (1024, 2048), "down_proj": (2048, 512)}


def fetch(name, first, last):
    done = subprocess.run(
        ["curl", "-sfL", "--retry", "3", "-r", f"{first}-{last}", BASE + name],
        capture_output=True,
        check=True,
        timeout=120,
    )
    if len(done.stdout) != last - first + 1:
        raise ValueError(f"Short read from {name}")
    return done.stdout


def weights(layer, expert):
    """Return float32 (gate, up, down), downloading 6 MB on first use."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for part, shape in PARTS.items():
        path = CACHE / f"{layer}_{expert}_{part}.bf16"
        if not path.exists():
            index = CACHE / "index.json"
            if not index.exists():
                subprocess.run(
                    [
                        "curl",
                        "-sfL",
                        "-o",
                        str(index),
                        BASE + "model.safetensors.index.json",
                    ],
                    check=True,
                    timeout=120,
                )
            key = f"model.language_model.layers.{layer}.mlp.experts.{part}"
            shard = json.loads(index.read_text())["weight_map"][key]
            size = struct.unpack("<Q", fetch(shard, 0, 7))[0]
            entry = json.loads(fetch(shard, 8, 7 + size))[key]
            if entry["dtype"] != "BF16" or entry["shape"] != [256, *shape]:
                raise ValueError(f"Unexpected layout for {key}")
            bytes_each = 2 * shape[0] * shape[1]
            start = 8 + size + entry["data_offsets"][0] + expert * bytes_each
            path.write_bytes(fetch(shard, start, start + bytes_each - 1))
        raw = np.fromfile(path, "<u2").astype(np.uint32) << 16
        out[part] = raw.view(np.float32).reshape(shape)
    joint = out["gate_up_proj"]
    return joint[:512], joint[512:], out["down_proj"]


def quantise(w):
    """INT4 with the least-squares clipping scale for each row. Returns (q, scale)."""
    peak = np.maximum(np.abs(w).max(1, keepdims=True), 1e-9)
    best, scale = np.full(peak.shape, np.inf), peak / 7
    for clip in np.linspace(0.35, 1, 14):
        s = peak * clip / 7
        error = ((np.clip(np.round(w / s), -8, 7) * s - w) ** 2).sum(1, keepdims=True)
        scale = np.where(error < best, s, scale)
        best = np.minimum(error, best)
    scale = scale.astype(np.float16).astype(np.float32)
    return np.clip(np.round(w / scale), -8, 7).astype(np.int8), scale
