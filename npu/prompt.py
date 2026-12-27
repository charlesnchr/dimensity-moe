"""What the phone needs to read a prompt many tokens at a time. The program for it is prompt.h.

usage: python npu/prompt.py nets [NAME...]   compile the wide networks, or only these
       python npu/prompt.py constants        every small constant of every layer in one file, with an index
       python npu/prompt.py index            how attention chooses what a token of a long text looks at
       python npu/prompt.py loads            which load of each of join.py's networks reads which matrix

The wide networks hold no weights of their own that count. Before a layer runs, the program points their loads at the
matrices of that layer, which the networks of join.py have in memory already. A load is recognised by the sizes of its
8 streams. `wide.loads` lists them: NETWORK MATRIX SIZE... with sizes in units of 32 bytes.
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import compact
import huffman
import join
import numpy as np
import whole
from join import MIB, NETS, PHONE
from mdla import LOAD
from whole import DIM, LAYERS, VALUES, H

WIDE = 128  # Tokens a network takes.
# The experts' networks, as groups of slots with so many rows each. Most experts serve a few tokens and some serve many.
EXPERTS = {"light": ((32, 8), (16, 16)), "heavy": ((16, 64),)}
MATRICES = ("attn.down", "attn.up", "mlp.down", "mlp.up", "in", "delta.z", "out", "shared.gate", "shared.up", "shared.down")  # fmt: skip
SAME = {"delta.qkv": "in", "attention.in": "in", "delta.out": "out", "attention.out": "out"}
# The matrices of each network, and how many copies of it the program keeps.
PARTS = {
    "mix": ("down", "up"),
    "delta": ("delta.qkv", "delta.z"),
    "state": (),
    "attention": ("attention.in", "attention.out"),
    "near": ("attention.in", "attention.out"),
    "ask": ("attention.in",),
    "look": (),
    "out": ("out",),
    "feed": ("shared.gate", "shared.up", "shared.down"),
    "light": (),
    "heavy": (),
    "grams": ("ple.key", "ple.value"),
    "taps": ("fc",),
    "known": ("known",),
}
SHAPES = {
    "down": (256, 4 * H),
    "up": (4 * H, 256),
    "delta.qkv": (4 * H, H),
    "delta.z": (2 * H, H),
    "attention.in": (36 * 256, H),
    "attention.out": (H, 2 * H),
    "out": (H, 2 * H),
    "shared.gate": (512, H),
    "shared.up": (512, H),
    "shared.down": (H, 512),
}
COPIES = {"mix": 2, "heavy": 2}
SEEN = {"near": 248, "attention": 1016}  # How many earlier tokens the attention networks can look back at.
# In long texts each token chooses what it looks at, and the cache lies in blocks of so many tokens. `ask` gives the queries, keys
# and values, and `look` reads one block at a time. The CPU puts together what the blocks gave. The masks for the blocks, and the
# results, are STRIDE bytes apart.
BLOCK, STRIDE = 2048, (1 << 20) + (64 << 10)


def compressed(blob):
    """The bodies of the compressed loads of a network."""
    head, found = np.uint32(0xA5 << 24 | LOAD << 7 | 65), []
    for shift in range(4):
        words = np.frombuffer(blob, "<u4", (len(blob) - shift) // 4, shift)
        for at in np.flatnonzero((words & 0xFF000FFF) == head).tolist():
            p = words[at + 1 : at + 66].tolist()
            if len(p) == 65 and p[25] & 0xFF in (0xC5, 0xD5) and all(0 < n < 1 << 20 for n in sizes(p)):
                found.append(p)
    return found


def dense_loads(blob):
    """The same without the experts', which are INT4."""
    return [p for p in compressed(blob) if p[25] & 0xFF == 0xD5]


def sizes(p):
    """The sizes / 32 of the 8 streams of a load."""
    return [p[i + 1] - p[i] for i in range(34, 42)]


def expected(q, p):
    """The sizes that the 8 streams of a matrix have with the code table of load `p`."""
    length = [(p[43 + i // 8] >> 4 * (i % 8) & 15) + 1 for i in range(16)]
    count = next(k for k in range(1, 17) if sum(2.0**-x for x in length[:k]) == 1)
    values = b"".join(int(v).to_bytes(4, "little") for v in p[45:49])[:count]
    size = np.full(256, 1000)
    if p[25] >> 16 & 7:  # An escape code, then the value in 8 bits.
        size[:] = length[p[25] >> 19] + 8
    for i, v in enumerate(values):
        if not (p[25] >> 16 & 7 and i == p[25] >> 19):
            size[v] = length[i]
    places, out = huffman.order(*q.shape, 32), []
    for s in range(huffman.STREAMS):
        lanes = size[q.reshape(-1)[places[s]].astype(np.uint8)]
        bits = lanes.sum(0) + lanes[:4].sum(0)  # Of INT8, a lane's first four weights come again at its end.
        out.append(-(-16 * int((-(-bits // huffman.PIECE)).sum()) // 32))
    return out


def matched(blob, matrices):
    """{name: sizes} of the loads that read `matrices`, {name: integers}. A stream may be a unit longer or shorter than
    expected, so take the assignment that fits best as a whole, and insist that any other is clearly worse. Several loads
    may read one matrix."""
    alike = {}
    for p in dense_loads(blob):
        alike.setdefault((p[5], *sizes(p)), p)
    found = {}
    for cols in {q.shape[1] for q in matrices.values()}:
        names = [k for k, q in matrices.items() if q.shape[1] == cols]
        some = [p for (wide, *_), p in alike.items() if wide == cols]
        off = np.array([[np.abs(np.subtract(expected(matrices[k], p), sizes(p))).sum() for p in some] for k in names])
        ways = sorted((sum(off[i, j] for i, j in enumerate(way)), way) for way in itertools.permutations(range(len(some)), len(names)))
        if not ways or ways[0][0] > 4 * len(names) or (len(ways) > 1 and ways[1][0] < ways[0][0] + 6):
            raise ValueError(f"It is not clear which loads of {cols} columns read {names}: {off.tolist()}")
        found |= {k: sizes(some[j]) for k, j in zip(names, ways[0][1])}
    return found


def loads_of(n):
    """The loads of join.py's network n, as {matrix number: sizes}. The shared expert is that of the layer before."""
    front = whole.Ours(n) if n < LAYERS else None
    want = {}
    if front:
        kinds = whole.ATTENTION if whole.full(n) else whole.DELTA
        want = {SAME.get(k, k): front.held(k)[0] for k in (*whole.MIX, *kinds)}
    if n:
        want |= {k: whole.Ours(n - 1).held(k)[0] for k in whole.SHARED}
    found = matched((PHONE / f"{n}.net").read_bytes(), want)
    return n, {MATRICES.index(k): s for k, s in found.items()}


def loads():
    lines = [ln for ln in (PHONE / "wide.loads").read_text().splitlines() if not ln[0].isdigit()] if (PHONE / "wide.loads").exists() else []  # fmt: skip
    with ProcessPoolExecutor(4) as pool:
        for n, found in pool.map(loads_of, range(LAYERS + 1)):
            lines += [f"{n} {k} {' '.join(map(str, s))}" for k, s in sorted(found.items())]
    (PHONE / "wide.loads").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} loads")


def plan(name, copy=0):
    """The buffers of a wide network, in the order of its inputs and outputs. See `wide_part` in layer.cpp."""
    b, into, out = WIDE, [], []
    if name == "mix":
        into, out = [(0, 8 * H * b), (8 * H * b, 512), (8 * H * b + 1024, 512)], [(0, 8 * H * b)]
    elif name == "delta":
        into = [(0, 2 * H * b), (2 * H * b, 2 * 64 * H)]
        out = [(0, 2 * 8192 * b), (2 * 8192 * b, 2 * 4096 * b), (2 * 12288 * b, 2 * 64 * b)]
    elif name == "state":
        # How much of the state is left, what was written and with which keys, and the new keys and queries.
        heads, size = 2 * 128 * DIM, 2 * VALUES * DIM * DIM
        into = [(0, 64), (4096, 32 * heads * b // 128), (4096 + 32 * heads * b // 128, 16 * heads * b // 128), (4096 + 48 * heads * b // 128, 32 * heads * b // 128)]
        out = [(0, 64 * heads * b // 128), (64 * heads * b // 128, 2 * 16 * 2 * b * b)]
        rows = [("in", "cache", 0, size)] + [("in", f"{name}{copy}.in", at, n) for at, n in into] + [("out", "cache", 0, size)]
        rows += [("out", f"{name}{copy}.out", at, n) for at, n in out]
        return "".join(f"{kind} {buffer} {at} {n}\n" for kind, buffer, at, n in rows)
    elif name == "ask":
        # The tokens, scale and bias of the matrix, gains, turns, and the matrix for the short queries and keys of sights.h.
        sizes = [2 * H * b, 18432, 18432, 9216, 512 * b, 512 * b, 2 * 5 * DIM * H]
        into = [(sum(sizes[:k]), size) for k, size in enumerate(sizes)]
        # Queries, keys and values of both groups of heads, gates, and the short queries and keys.
        sizes = [4096 * b, 4096 * b, *[512 * b] * 4, 8192 * b, 2 * 5 * DIM * b]
        out = [(sum(sizes[:k]), size) for k, size in enumerate(sizes)]
    elif name == "look":
        rows = [("in", "ask0.out", 4096 * b * h, 4096 * b) for h in range(2)] + [("in", "look0.in", 0, 2 * b * BLOCK)]
        rows += [("in", "cache", 512 * BLOCK * k, 512 * BLOCK) for k in range(4)]
        for h in range(2):  # What each head of each token read, its best score, and the share of that.
            rows += [("out", "look0.out", 4096 * b * h, 4096 * b), *(("out", "look0.out", MIB + 4096 * (2 * h + k), 16 * b) for k in range(2))]
        return "".join(f"{kind} {buffer} {at} {n}\n" for kind, buffer, at, n in rows)
    elif name in SEEN:
        # The tokens, scale and bias of the first matrix, gains, turns, which places of the cache are empty, and the cache.
        sizes = [2 * H * b, 18432, 18432, 9216, 512 * b, 512 * b, 2 * SEEN[name]]
        into = [(sum(sizes[:k]), size) for k, size in enumerate(sizes)]
        out = [(at * 2 * H, H * b) for at in (0, b // 2)] + [(2 * H * b + 512 * b * k, 512 * b) for k in range(4)]
        cache = [("in", "cache", at + 512 * join.SPAN * h, 512 * SEEN[name]) for at in (0, 1024 * join.SPAN) for h in range(2)]
        rows = [("in", f"{name}{copy}.in", at, size) for at, size in into] + cache + [("out", f"{name}{copy}.out", at, size) for at, size in out]
        return "".join(f"{kind} {buffer} {at} {size}\n" for kind, buffer, at, size in rows)
    elif name == "out":
        into, out = [(at * 8192, 8192 * b // 2) for at in (0, b // 2)], [(at * 2 * H, H * b) for at in (0, b // 2)]
    elif name == "feed":
        into = [(0, 2 * H * b), *((2 * H * b + 1024 * k, 1024) for k in range(4)), (2 * H * b + 4096, 2 * 512 * H)]
        out = [(0, 1024 * b), (1024 * b, 2 * H * b)]
    elif name in EXPERTS:
        size = 2 * H * sum(n * rows for n, rows in EXPERTS[name])
        slots = sum(n for n, _ in EXPERTS[name])
        into, out = [(0, size), *((size + 1024 * k, 1024) for k in range(2 * slots))], [(0, size)]
    elif name == "grams":
        into, out = [(0, 2 * H * b)], [(0, 8 * H * b), (8 * H * b, 2 * H * b)]
    elif name == "taps":
        into, out = [(0, 10 * H * b)], [(0, 2 * H * b)]
    elif name == "known":
        into, out = [(0, 2 * H * b)], [(0, 2 * 20 * DIM * b)]
    rows = [("in", at, size) for at, size in into] + [("out", at, size) for at, size in out]
    return "".join(f"{kind} {name}{copy}.{kind} {at} {size}\n" for kind, at, size in rows)


def thin(shape, k):
    """A matrix that is mostly zeros, so that it takes little room, and that differs from all others in the sizes of its
    streams. Stream s holds rows 2 s and 2 s + 1 of every 16. The k-th matrix has more ones in some of the first four."""
    share = np.full(16, 0.06)
    for s in range(4):
        share[2 * s : 2 * s + 2] += 0.03 * (k >> 2 * s & 3)
    draw = np.random.default_rng(k).random(shape, np.float32)
    q = (draw < np.resize(share, shape[0])[:, None]).astype(np.int8)
    q[draw < 0.01] = -1  # With two values only, every weight would take one bit and all sizes would be the same.
    return q


def net(name):
    """Compile a wide network. Its weights are never used, so they only have to tell its loads apart."""
    folder = NETS / f"wide.{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.iterdir():
        f.unlink()
    part, some = f"wide:{'attention' if name in SEEN else name}", {}
    if name in ("taps", "known"):  # These two and the n-grams serve one layer only, so they keep their own weights.
        import draft

        draft.constants(folder)
        shape = {"fc": (H, 5 * H), "known": (20 * DIM, H)}
        some = {k: np.fromfile(folder / f"{k}.q4", np.int8).reshape(shape[k]) for k in PARTS[name]}
    elif name == "grams":
        some = {k: whole.Ours(1).held(k)[0] for k in PARTS[name]}
    elif name in EXPERTS:
        part = "wide:experts:" + "+".join(f"{n}x{rows}" for n, rows in EXPERTS[name])
        for k in range(3 * sum(n for n, _ in EXPERTS[name])):
            thin((H, 512) if k % 3 == 2 else (512, H), k).tofile(folder / f"slot.{k}.q4")
    else:
        some = {k: thin(SHAPES[k], i) for i, k in enumerate(PARTS[name])}
    for k, q in some.items():
        q.tofile(folder / f"{k}.q4")
    seen = {"CONTEXT": str(SEEN.get(name, BLOCK))} if name in (*SEEN, "look") else {}
    made = compact.network(part, WIDE, f"wide-{name}", f"{compact.SMALL} {compact.CORES}", folder, **seen)
    blob = made.read_bytes()
    made.replace(PHONE / f"{name}.net")
    if name in EXPERTS:
        found = numbered(blob, 3 * sum(n for n, _ in EXPERTS[name]))
    else:
        sized = matched if name in ("taps", "known", "grams") else counted
        found = {k: s for k, s in enumerate(sized(blob, some)[n] for n in PARTS[name])} if some else {}
    for c in range(COPIES.get(name, 1)):
        (PHONE / f"{name}{c}.plan").write_text(plan(name, c))
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    return name, len(blob), [f"{name} {k} {' '.join(map(str, s))}" for k, s in sorted(found.items())]


def counted(blob, matrices):
    """{name: sizes} of the loads of a few matrices from `thin`, numbered in this order. The k-th has a first stream that is
    k times 2.8% longer than the others."""
    found = {}
    for p in dense_loads(blob):
        s = sizes(p)
        k = round((s[0] / np.median(s[1:]) - 1) / 0.028)
        if k < len(matrices) and list(matrices.values())[k].shape[1] == p[5]:
            found[list(matrices)[k]] = s
    if len(found) != len(matrices):
        raise ValueError(f"Found only {sorted(found)}")
    return found


def numbered(blob, count):
    """{k: sizes} of the loads of `count` matrices from `thin`. Gate, up and down have the same size without the ones."""
    loads = [p for p in compressed(blob) if p[25] & 0xFF == 0xC5]
    return {k: sizes(p) for k, p in numbered_loads(loads, count).items()}


def numbered_loads(loads, count):
    size = np.array([sizes(p) for p in loads])
    more = size[:, :4] - np.median(size[:, 4:])  # The last four streams have no additional ones.
    digit = np.rint(more / np.median(more[more > more.max() * 0.85]) * 3).astype(int)
    found = {int(d @ [1, 4, 16, 64]): p for d, p in zip(digit, loads)}
    if sorted(found) != list(range(count)) or len(loads) != count or len({tuple(s) for s in size.tolist()}) != count:
        raise ValueError(f"Cannot tell {len(loads)} loads apart")
    return dict(sorted(found.items()))


def numbered_places(loads, count):
    """For loads as (list, place, body) the list and place of each of the `count` matrices, in order."""
    where = {id(p): (n, place) for n, place, p in loads}
    return [where[id(p)] for p in numbered_loads([p for _, _, p in loads], count).values()]


def nets(only):
    path = PHONE / "wide.loads"
    names = only or list(PARTS)
    lines = [ln for ln in (path.read_text().splitlines() if path.exists() else []) if ln.split()[0] not in names]
    with ThreadPoolExecutor(5) as pool:
        for name, size, mine in pool.map(net, names):
            print(f"{name:10} {size / 1e6:5.1f} MB, {len(mine)} loads", flush=True)
            lines += mine
    path.write_text("\n".join(lines) + "\n")


def index():
    """index.f16 holds what the attention layers choose earlier tokens with, one layer after another: the matrix that gives four short
    queries and a key for each token, [5 * 128, 2048], and the gains of the queries and of the keys, [128] each."""
    with (PHONE / "index.f16").open("wb") as out:
        for n in filter(whole.full, range(LAYERS)):
            w, name = whole.Original(n), "self_attn.indexer"
            for a in (w.tensor(f"{name}.index_qk_proj"), 1 + w.small(f"{name}.q_layernorm"), 1 + w.small(f"{name}.k_layernorm")):
                out.write(a.astype("<f2").tobytes())


def constants():
    """wide.small holds the FP16 constants of every layer as join.py gives them to its networks. wide.index says where:
    LAYER NAME FIRST COUNT, counted in values. Layer 40 is the drafter."""
    import draft

    folder, at, lines = NETS / "wide.constants", 0, []
    folder.mkdir(parents=True, exist_ok=True)
    with (PHONE / "wide.small").open("wb") as out:
        for n in range(LAYERS + 1):
            for f in folder.iterdir():
                f.unlink()
            if n == LAYERS:
                draft.constants(folder)
            else:
                join.experts_in(folder, n, [])
                join.front_in(folder, n)
                if n == 1:
                    join.words_in(folder)
            for f in sorted(folder.glob("*.f16")):
                a = np.fromfile(f, "<f2")
                lines.append(f"{n} {f.stem} {at} {len(a)}")
                out.write(a.tobytes().ljust(-(-len(a) // 32) * 64, b"\0"))
                at += -(-len(a) // 32) * 32
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    (PHONE / "wide.index").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} constants, {2 * at / 1e6:.0f} MB")


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or ["help"]
    if mode == "nets":
        nets(args)
    elif mode in ("constants", "loads", "index"):
        globals()[mode]()
    else:
        raise SystemExit(__doc__)
