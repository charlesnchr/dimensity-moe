"""Forecast which experts a layer will want while the NPU still works on the layer before, so that they can be read early.

usage: python npu/ahead.py record     what every layer's router sees in seven texts, from whole.py. About three minutes
       python npu/ahead.py fit        fit on four of them, test on the other three, write ahead.bin for the phone

The input of layer L's router is estimated from the residual in the middle of layer L - 1, which is in memory before the NPU
begins the next step. For each channel, four coefficients mix the four normalised streams. The layer's own router then scores
all experts. `Model::forecast` in chat.cpp does the same on the phone.

ahead.bin is f32 [40, 4, 2048] of coefficients, INT8 [40, 256, 2048] of routers and f32 [40, 256] of their rows' scales. Layer 0
has no layer before it, and its coefficients are zeros that nobody reads.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import draft
import join
import numpy as np
import whole
from whole import LAYERS, STREAMS, H, rms

FOLDER = whole.FOLDER / "ahead"
LEARN, TEST = [f"{n}.calibration" for n in ("database", "repairs", "train", "recipe")], ["code", "trip", "story"]


def record():
    FOLDER.mkdir(exist_ok=True)
    texts, start, seen = draft.texts(), time.time(), []
    run = whole.Pass([texts[n][0] + texts[n][1] for n in LEARN + TEST])
    run.middles = []
    experts = run.experts
    run.experts = lambda w, x: (seen.append(x), experts(w, x))[1]
    note = {"first": run.first.tolist(), "start": [len(texts[n][0]) for n in LEARN + TEST]}
    (FOLDER / "texts.json").write_text(json.dumps(note))
    r = np.repeat(whole.embed_ours(np.concatenate(run.texts))[:, None], STREAMS, 1)
    for w in whole.ready(whole.Ours, range(LAYERS)):
        r = run.layer(w, r)
        np.savez(FOLDER / f"{w.layer}.npz", r=run.middles.pop().astype(np.float16), x=seen.pop().astype(np.float16), pick=np.sort(run.picks, 1))
        print(f"layer {w.layer}, {time.time() - start:.0f} s", flush=True)


def recorded(layer, what):
    with np.load(FOLDER / f"{layer}.npz") as f:
        return f[what].astype(np.float32)


def fitted(layer):
    """The coefficients of a layer, its router in INT8 with scales, and how many of a token's eight experts are among the best 8
    and 12 of the forecast, on the texts that the fit has not seen."""
    gate = whole.Ours(layer).small("mlp.gate").reshape(-1, H)
    scale = np.abs(gate).max(1, keepdims=True) / 127
    q = np.round(gate / scale)
    kept = q.astype(np.int8), scale[:, 0].astype("<f4")
    if not layer:
        return np.zeros((STREAMS, H), "<f4"), *kept, None
    learn = json.loads((FOLDER / "texts.json").read_text())["first"][len(LEARN)]
    x, streams = recorded(layer, "x"), rms(recorded(layer - 1, "r"))
    a = streams[:learn].transpose(2, 0, 1)
    square = a.transpose(0, 2, 1) @ a
    square += 1e-3 * np.trace(square, axis1=1, axis2=2)[:, None, None] * np.eye(STREAMS)
    mix = np.linalg.solve(square, a.transpose(0, 2, 1) @ x[:learn].T[:, :, None])[..., 0].T.astype("<f4")
    guess = np.einsum("tch,ch->th", streams[learn:], mix)
    guess = np.round(guess / np.abs(guess).max(1, keepdims=True) * 127)
    likely, real = np.argsort(-(guess @ (q * scale).T), 1), np.argsort(-(x[learn:] @ gate.T), 1)[:, :8]
    return mix, *kept, [(likely[:, :k, None] == real[:, None]).any(1).mean() for k in (8, 12)]


def fit():
    with ProcessPoolExecutor(5) as pool:
        mix, gate, scale, share = zip(*pool.map(fitted, range(LAYERS)), strict=True)
    print("share of a token's eight experts among the best 8 and 12 of the forecast:", np.mean(share[1:], 0).round(3))
    (join.PHONE / "ahead.bin").write_bytes(b"".join(np.stack(a).tobytes() for a in (mix, gate, scale)))


if __name__ == "__main__":
    if sys.argv[1:] not in (["record"], ["fit"]):
        raise SystemExit(__doc__)
    {"record": record, "fit": fit}[sys.argv[1]]()
