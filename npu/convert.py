"""Write every layer of the original model in the format of huffman.py, for the phone and for whole.py.

usage: python npu/convert.py [LAYER...]     all layers and `outside`, or only these

Run `python npu/whole.py original` first. It gives the mean inputs that the biases need. build/npu/model/ours/LAYER holds

NAME.npz             a large matrix: integers, row scales / UNIT and the bias in natural units
experts.q4           all 256 experts, two weights to a byte, for whole.py
experts.scale.f16    their row scales / UNIT, [expert, 3072]
experts.bits         their streams one after another, each expert starting on 256 bytes
experts.start        u32 [expert, 27]: where each stream starts, / 32
experts.table        u32 [3, 6]: the code table of gate, up and down, as a LOAD command holds it
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import huffman
import numpy as np
import whole
from compact import RECIPE, small

EXPERTS, ALIGN = 256, 256
KIND = dict.fromkeys(whole.SHARED, "shared") | dict.fromkeys(
    ("delta.out", "attention.out"), "out"
)
KIND |= dict.fromkeys(("delta.qkv", "delta.z", "attention.in"), "in")


def dense(w, short, folder):
    full = w.matrix(short).astype(np.float32)
    q, s, count = small(full, KIND.get(short, "mix"))
    held = (s / whole.UNIT).astype(np.float16)
    with np.load(whole.MEANS / f"{w.layer}.npz") as f:
        mean = f[short]
    bias = full @ mean - (q @ mean) * held.reshape(-1).astype(np.float32) * np.float32(
        whole.UNIT
    )
    np.savez(folder / f"{short}.npz", q=q, s=held, bias=bias.astype(np.float32))
    return q.size, huffman.cost(count, 8) * q.size


def convert(layer):
    start = time.time()
    w, folder = whole.Original(layer), whole.OURS / str(layer)
    folder.mkdir(parents=True, exist_ok=True)
    sizes = np.sum([dense(w, short, folder) for short in whole.matrices(layer)], 0)
    note = {
        "layer": layer,
        "dense": float(sizes[1] / sizes[0]),
        "weights": int(sizes[0]),
    }
    if layer != "outside":
        kept, counts, scales = (
            np.empty((EXPERTS, 3), object),
            0,
            np.empty((EXPERTS, 3072), np.float16),
        )
        for e in range(EXPERTS):
            parts = [huffman.fit(m, *RECIPE["expert"]) for m in w.expert(e)]
            counts = counts + np.stack([p[2] for p in parts])
            scales[e] = np.concatenate([p[1].reshape(-1) for p in parts]) / whole.UNIT
            for j, p in enumerate(parts):
                kept[e, j] = p[0]
        books = [huffman.book(c) for c in counts]
        starts, at = np.empty((EXPERTS, 27), np.uint32), 0
        with (
            (folder / "experts.bits").open("wb") as bits,
            (folder / "experts.q4").open("wb") as packed,
        ):
            for e in range(EXPERTS):
                data = b""
                for j in range(3):
                    q = kept[e, j]
                    d, s = huffman.pack(q, *books[j])
                    starts[e, 9 * j : 9 * j + 9] = (at + len(data) + np.array(s)) // 32
                    data += d
                    pair = (q.reshape(-1) + 8).astype(np.uint8)
                    packed.write((pair[::2] | pair[1::2] << 4).tobytes())
                data += bytes(-len(data) % ALIGN)
                bits.write(data)
                at += len(data)
        scales.tofile(folder / "experts.scale.f16")
        starts.tofile(folder / "experts.start")
        np.array([huffman.table(*b) for b in books], np.uint32).tofile(
            folder / "experts.table"
        )
        note["expert MiB"] = at / EXPERTS / 2**20
    note["seconds"] = round(time.time() - start)
    (folder / "note.json").write_text(json.dumps(note))
    return note


def main(layers):
    start = time.time()
    with ProcessPoolExecutor(12) as pool:
        for note in pool.map(convert, layers):
            print(note, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(
        [a if a == "outside" else int(a) for a in sys.argv[1:]]
        or [*range(whole.LAYERS), "outside"]
    )
