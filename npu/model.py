"""The whole original model on this machine, layer by layer.

usage: python npu/model.py fetch [LAYER...]   download all layers, or these, and the parts outside the layers
       python npu/model.py missing            what has not arrived yet

Every tensor is a file in build/npu/model/LAYER or build/npu/model/outside, in BF16 as in the checkpoint. The two expert
tensors of a layer are cut into pieces of 128 MiB. The tables of the n-gram embedding are left out unless named.
"""

import json
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from original import BASE, fetch

FOLDER, PIECE, LAYERS = Path("build/npu/model"), 128 << 20, 40
PREFIX = "model.language_model."
OUTSIDE = ("lm_head", PREFIX + "embed_tokens", PREFIX + "hyper_connection_mixer")
LARGE = "ngram_embedding.shard_"


def index():
    """The shard of every tensor, and where each lies in its shard: {name: (shard, first, last + 1, shape)}."""
    path = FOLDER / "index.json"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            ["curl", "-sfL", BASE + "model.safetensors.index.json"],
            capture_output=True,
            check=True,
            timeout=120,
        )
        where = json.loads(done.stdout)["weight_map"]

        def head(shard):
            size = struct.unpack("<Q", fetch(shard, 0, 7))[0]
            return shard, 8 + size, json.loads(fetch(shard, 8, 7 + size))

        found = {}
        with ThreadPoolExecutor(8) as pool:
            for shard, start, entries in pool.map(head, sorted(set(where.values()))):
                for name, e in entries.items():
                    if name != "__metadata__":
                        a, b = e["data_offsets"]
                        found[name] = (shard, start + a, start + b, e["shape"])
        if set(found) != set(where):
            raise ValueError("The shards do not hold what the index names")
        path.write_text(json.dumps(found))
    return json.loads(path.read_text())


def jobs(layers, tables=False):
    """[(shard, first, last, file)] for these layers and everything outside the layers."""
    out = []
    for name, (shard, a, b, _) in index().items():
        if name.startswith(PREFIX + "layers."):
            layer, short = name.removeprefix(PREFIX + "layers.").split(".", 1)
            if int(layer) not in layers or (LARGE in short and not tables):
                continue
            folder = FOLDER / layer
        elif name.startswith(OUTSIDE):
            folder, short = FOLDER / "outside", name.removeprefix(PREFIX)
        else:
            continue
        cut = b - a > PIECE
        for i, at in enumerate(range(a, b, PIECE)):
            path = folder / (short + (f".{i:02d}" if cut else ""))
            out.append((shard, at, min(b, at + PIECE) - 1, path))
    return out


def lacks(job):
    _, a, b, path = job
    return not path.exists() or path.stat().st_size != b - a + 1


def get(job):
    shard, a, b, path = job
    if not lacks(job):
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    subprocess.run(
        [
            "curl",
            "-sfL",
            "--retry",
            "8",
            "--retry-all-errors",
            "-r",
            f"{a}-{b}",
            "-o",
            part,
            BASE + shard,
        ],
        check=True,
        timeout=1800,
    )
    if part.stat().st_size != b - a + 1:
        raise ValueError(f"Short read of {path}")
    part.rename(path)
    return b - a + 1


def main(mode, *layers):
    todo = jobs({int(x) for x in layers} or set(range(LAYERS)))
    left = [j for j in todo if lacks(j)]
    size = sum(j[2] - j[1] + 1 for j in left)
    print(f"{len(left)} of {len(todo)} files to fetch, {size / 1e9:.1f} GB", flush=True)
    if mode == "missing":
        return
    done = 0
    with ThreadPoolExecutor(12) as pool:
        for n, got in enumerate(pool.map(get, left), 1):
            done += got
            if n % 25 == 0 or n == len(left):
                print(f"{n} files, {done / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] not in (["fetch"], ["missing"]):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
