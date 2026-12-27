"""Everything the phone needs to run the whole model, from the weights that convert.py wrote.

usage: python npu/join.py nets [N...]      compile the 41 networks, or only these
       python npu/join.py draft [words]    the drafter's network, its words and its tables, or only the latter two
       python npu/join.py experts [small]  all 10,240 experts in one file, with where each lies
       python npu/join.py words            the word table in INT8, and the code books of the n-gram table
       python npu/join.py finer            only the finer rows for words that INT8 gets wrong
       python npu/join.py check            the size of all files

Network 0 is the front of layer 0. Network N runs the experts of layer N - 1 and then the front of layer N. Network 40
runs the last experts, the final mix and the scores of all words. Everything goes to build/npu/model/phone.

The drafter has a second network, draft.long, that looks back at 4,096 tokens and not 1,024. For long texts the attention layers
use networks of steps.py.

A network has three files. N.net is the program. N.plan names the buffer of each input and output, with `in` or `out`,
the offset and the size. Networks that name the same buffer share it, so that nothing is copied from one to the next.
N.load is what `Choice` in session.h reads, followed by the experts that are compiled into the program.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import compact
import misses
import numpy as np
import whole
from whole import DIM, LAYERS, VALUES, WIDE, H

PHONE, NETS = whole.FOLDER / "phone", whole.FOLDER / "nets"
ROOM = range(56, 257, 8)
TOKENS, SLOTS, SPAN = (
    4,
    24,
    1024,
)  # Tokens a pass, experts a pass, and old plus new positions. Four tokens want 24 experts at most.
PAST, SLICES, FRONT, MIB = SPAN - TOKENS, 8, 65536, 1 << 20
LONG = 4096  # What the drafter sees of texts beyond the first span.
FAINT = 16  # Residual streams of the layers before this one can be so small that the 1e-6 in their norm counts.
ROUTES = [Path(f"build/npu/routes/routes-{t}.bin") for t in "abc"]


def popular():
    """Each layer's experts by how often the engine's chats used them, [layer, 256]."""
    chats = {}
    for path in ROUTES:
        chats |= misses.read_bin(path)
    return np.argsort(-misses.usage(chats.values()), 1, kind="stable")


def half(folder, name, a):
    a = np.asarray(a, np.float32).astype(np.float16)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} does not fit in FP16")
    a.tofile(folder / f"{name}.f16")


def large(folder, w, short, name=None, rows=slice(None)):
    """A matrix as `packed` in layer.cpp reads it. The factors belong to the graph, which halves each stream's share
    and gives DeltaNet's last matrix vectors of length 1."""
    q, s, bias = w.held(short)
    out = 2 if short in ("delta.out", "shared.down", "attention.out") else 1
    into = np.sqrt(DIM) if short == "delta.out" else 1
    scale = (s[rows, 0] / whole.UNIT * out * into).astype(np.float16)
    name = name or short
    q[rows].tofile(folder / f"{name}.q4")
    scale.tofile(folder / f"{name}.scale.f16")
    half(folder, f"{name}.bias", bias[rows] * out / scale.astype(np.float32))


def experts_in(folder, layer, chosen):
    """The shared expert, and those that are compiled in."""
    w = whole.Ours(layer)
    for short in whole.SHARED:
        large(folder, w, short)
    half(folder, "shared.open", w.small("mlp.shared_expert_gate"))
    packed = np.memmap(whole.OURS / str(layer) / "experts.q4", np.uint8, "r").reshape(
        256, 3, -1
    )
    parts = []
    for k, e in enumerate(chosen):
        for j in range(3):
            two = packed[e, j]
            q = np.stack([two & 15, two >> 4], 1).astype(np.int8).reshape(
                (H, 512) if j == 2 else (512, H)
            ) - np.int8(8)
            q.tofile(folder / f"slot.{3 * k + j}.q4")
            parts.append(q)
    return parts


def front_in(folder, layer):
    w = whole.Ours(layer)
    if layer < FAINT:
        (folder / "faint").touch()
    if layer in whole.TAPS:
        (folder / "tap").touch()
    for short in ("attn", "mlp"):
        long = f"{short}_hyper_connection"
        half(folder, f"{short}.gain", (1 + w.small(f"{long}.hc_norm")) * np.sqrt(H) / 4)
        half(folder, f"{short}.inject", w.small(f"{long}.block_inject_weight"))
    half(folder, "router", w.small("mlp.gate"))
    for short in (*whole.MIX, *(whole.ATTENTION if whole.full(layer) else whole.DELTA)):
        large(folder, w, short)
    if whole.full(layer):
        q, k = (1 + w.small(f"self_attn.{n}_norm") for n in "qk")
        half(
            folder,
            "attention.gain",
            np.tile(np.vstack([np.tile(16 * q, (whole.EACH, 1)), k]), (whole.PAIR, 1)),
        )
    else:
        half(folder, "delta.kernel", w.small("linear_attn.conv1d").reshape(-1, 4).T)
        half(folder, "delta.a", w.small("linear_attn.in_proj_a") / 2)
        half(folder, "delta.b", w.small("linear_attn.in_proj_b"))
        half(folder, "delta.offset", w.small("linear_attn.dt_bias") / 2)
        half(folder, "delta.rate", np.exp(w.small("linear_attn.A_log")))


def words_in(folder):
    w = whole.Ours(1)
    for short in whole.WORDS:
        large(folder, w, short)
    key, query, conv = (1 + w.small(f"ple.norm_{n}") for n in ("key", "query", "conv"))
    half(folder, "ple.gain", key * query * np.sqrt(H))
    for k, row in enumerate(w.small("ple.conv1d").reshape(-1, 4).T):
        half(folder, f"ple.kernel{k}", row * conv * np.sqrt(H))


def last_in(folder):
    w = whole.Ours("outside")
    half(
        folder,
        "final.gain",
        (1 + w.small("hyper_connection_mixer.hc_norm")) * np.sqrt(H) / 4,
    )
    for short in ("final.down", "final.up"):
        large(folder, w, short)
    size = len(w.held("head")[0]) // SLICES
    for k in range(SLICES):
        large(folder, w, "head", f"head{k}", slice(k * size, (k + 1) * size))


def part(n):
    if n == 0:
        return "front"
    return f"{'last' if n == LAYERS else 'words' if n == 1 else 'turn' if whole.full(n) else 'step'}:{SLOTS}"


def plan(n, span=SPAN):
    """The buffers of a network in the order of its inputs and outputs. An attention layer's values come 1 KiB times the
    span after its keys."""
    into, out, b = [], [], TOKENS
    before, after = (n - 1) % 2, n % 2
    into.append((f"r{before}", 0, 8 * H * b))
    if n:
        into += [(f"bank{n - 1}", 0, 2 * H * b), (f"share{before}", 0, 8 * b)]
        into += [("given", 256 * k, 2 * b) for k in range(SLOTS)]
        into += [
            (f"now{n - 1}", 6144 * k + at, size)
            for k in range(SLOTS)
            for at, size in ((0, 1024), (1024, 1024), (2048, 4096))
        ]
    if n == 1:
        into += [("words", 0, 2 * H * b), ("past", 0, 8 * H * 9)]
    if n == LAYERS:
        out.append(("hidden", 0, 2 * H * b))
        size = 2 * b * 248320 // SLICES
        out += [("scores", k * size, size) for k in range(SLICES)]
    else:
        out += [
            ("score", 0, 512 * b),
            (f"r{after}", 0, 8 * H * b),
            (f"bank{n}", 0, 2 * H * b),
            (f"share{after}", 0, 8 * b),
        ]
        if whole.full(n):
            size = 2 * 2 * (span - TOKENS) * WIDE
            into += [
                (f"own{n}", 0, size),
                (f"own{n}", 1024 * span, size),
                ("unseen", 0, 2 * 16 * b * span),
            ]
            into += [
                (name, 0, 2 * b * whole.ROWS * WIDE) for name in ("cosine", "sine")
            ]
            out += [(f"kept{n}", at, 2 * 2 * b * WIDE) for at in (0, 65536)]
        else:
            into += [
                (f"own{n}", 0, 2 * VALUES * DIM * DIM),
                (f"own{n}", MIB, 2 * 3 * 8192),
            ]
            out += [
                (f"kept{n}", 0, 2 * b * 8192),
                (f"kept{n}", 65536, 2 * VALUES * b * DIM),
            ]
            out += [
                (f"kept{n}", 98304, 2 * VALUES * b * DIM),
                (f"kept{n}", 131072, 2 * VALUES * b),
                (f"kept{n}", 135168, 2 * VALUES * b * b),
            ]
        if n in whole.TAPS:
            out.append((f"tap{whole.TAPS.index(n)}", 0, 2 * H * b))
        if n == 1:
            out.append((f"kept{n}", 196608, 8 * H * b))
    return "".join(
        f"{kind} {name} {at} {size}\n"
        for kind, rows in (("in", into), ("out", out))
        for name, at, size in rows
    )


def net(n, chosen, span=SPAN):
    """Write a network's constants, compile it and find its experts' loads."""
    start, folder = time.time(), NETS / f"{n}.{span}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.iterdir():
        f.unlink()
    parts = experts_in(folder, n - 1, chosen) if n else []
    if n < LAYERS:
        front_in(folder, n)
    if n == 1:
        words_in(folder)
    if n == LAYERS:
        last_in(folder)
    made = compact.network(
        part(n),
        TOKENS,
        f"joined{n}.{span}",
        f"{compact.SMALL} {compact.CORES}",
        folder,
        CONTEXT=str(span - TOKENS),
    )
    name = f"{n}.long" if span == LONG else str(n)
    made.replace(PHONE / f"{name}.net")
    (PHONE / f"{name}.plan").write_text(plan(n, span))
    if n:
        role = compact.roles((PHONE / f"{name}.net").read_bytes(), parts)
        if (
            sorted(r for r, _ in role) != list(range(3 * SLOTS))
            or len({tuple(s) for _, s in role}) < 3 * SLOTS
        ):
            raise ValueError(f"Network {n}: cannot tell which load reads which expert")
        table = np.fromfile(whole.OURS / str(n - 1) / "experts.table", "<u4")
        head = [0, SLOTS, 0, len(role), *(x for r, sizes in role for x in (r, *sizes))]
        np.concatenate([np.array(head, "<u4"), table, np.array(chosen, "<u4")]).tofile(
            PHONE / f"{n}.load"
        )
    for f in folder.iterdir():
        f.unlink()
    size = (PHONE / f"{name}.net").stat().st_size
    return (
        f"network {name:7} {part(n):8} {size / 1e6:6.1f} MB, {time.time() - start:.0f} s"
    )


def nets(only):
    PHONE.mkdir(exist_ok=True)
    order = popular()
    jobs = [
        (n, order[n - 1, :SLOTS].tolist() if n else [])
        for n in only or range(LAYERS + 1)
    ]
    with ProcessPoolExecutor(4) as pool:
        for text in pool.map(net, *zip(*jobs)):
            print(text, flush=True)


def experts(name="experts"):
    """experts.bits: every layer's experts, each layer with places of one size. experts.index: u64 offset of the layer
    and u64 size of a place, then u32 [256, 27] from convert.py relative to the place. order: by popularity. tables: u32
    [layer, 3, 6], the code tables of gate, up and down. With `small`, files of that name for a second, smaller form of the experts.
    Experts that this form was not made for have scales of zero. They become holes in the file, which take no room."""
    PHONE.mkdir(exist_ok=True)
    at, index = 0, []
    with (
        (PHONE / f"{name}.bits").open("wb") as out,
        (PHONE / f"{name}.scale").open("wb") as scales,
    ):
        for n in range(LAYERS):
            folder = whole.OURS / str(n)
            start = np.fromfile(folder / "experts.start", "<u4").reshape(256, 27)
            bits = np.memmap(folder / "experts.bits", np.uint8, "r")
            ends = np.append(start[1:, 0], len(bits) // 32)
            s = np.fromfile(folder / "experts.scale.f16", "<f2").reshape(256, 3072)
            made = np.flatnonzero(s.any(1))
            place = int(-(-(ends - start[:, 0])[made].max() * 32 // 4096) * 4096)
            for e in made.tolist():
                out.seek(at + e * place)
                out.write(bits[32 * int(start[e, 0]) : 32 * int(ends[e])].tobytes().ljust(place, b"\0"))
            index += [
                np.array([at, place], "<u8").tobytes(),
                (start - start[:, :1]).astype("<u4").tobytes(),
            ]
            at += 256 * place
            s[:, 1024:] *= 2  # The graph works with half of each stream's share.
            scales.write(s.tobytes())
        out.truncate(at)
    (PHONE / f"{name}.index").write_bytes(b"".join(index))
    np.stack([np.fromfile(whole.OURS / str(n) / "experts.table", "<u4") for n in range(LAYERS)]).tofile(PHONE / f"{name}.tables")
    popular().astype("<u4").tofile(PHONE / "experts.order")
    room().astype("u1").tofile(PHONE / "experts.room")
    print(f"{LAYERS * 256} experts, {at / 2**30:.2f} GiB")


def misses_of(job):
    """How many experts of one layer are missing in a pass, for each number of them that is held."""
    order, uses = job
    start = np.zeros(256)
    start[order] = 0.5 * (256 - np.arange(256)) / 256
    out = []
    for held in ROOM:
        here, worth, late = np.zeros(256, bool), start.copy(), 0
        here[order[:held]] = True
        for want in uses:
            worth *= 0.97
            new = want[~here[want]]
            late += len(new)
            if len(new):
                keep = np.where(here, worth, np.inf)
                keep[want] = np.inf
                here[np.argpartition(keep, len(new))[: len(new)]], here[new] = False, True
            worth[want] += 1
        out.append(late / len(uses))
    return out


def room():
    """The layer that gains most from eight more places, again and again, starting from ROOM[0] experts in each."""
    order, chats = popular(), {}
    for path in ROUTES:
        chats |= misses.read_bin(path)
    passes = [layers for chat in chats.values() for reply, _, layers in chat if reply]
    with ProcessPoolExecutor(6) as pool:
        late = list(pool.map(misses_of, [(order[n], [np.array(p[n]) for p in passes]) for n in range(LAYERS)]))
    gain, at, out = -np.diff(np.array(late), axis=1), np.zeros(LAYERS, int), []
    while (at < gain.shape[1]).any():
        best = np.where(at < gain.shape[1], gain[range(LAYERS), np.minimum(at, gain.shape[1] - 1)], -1).argmax()
        out.append(best)
        at[best] += 1
    return np.array(out)


def words():
    """words.q8 is the word table in INT8, words.scale its FP16 row scales. grams.book is what turns tokens into rows of
    the n-gram table: i64 [3] factors, [16] offsets, [16] sizes, then for each of 128 shards a unit and a code book."""
    PHONE.mkdir(exist_ok=True)
    with (
        (PHONE / "words.q8").open("wb") as out,
        (PHONE / "words.scale").open("wb") as scales,
    ):
        for piece in whole.embedding():
            w = whole.wide(piece).reshape(-1, H)
            s = (np.abs(w).max(1, keepdims=True) / 127).astype(np.float16)
            s = np.maximum(s, np.float16(6e-8))
            out.write(
                np.clip(np.round(w / s.astype(np.float32)), -127, 127)
                .astype(np.int8)
                .tobytes()
            )
            scales.write(s.tobytes())
    finer()
    raw, shards, times, offsets, sizes = whole.table()
    book = [times.tobytes(), offsets.tobytes(), sizes.tobytes()]
    for t in shards:
        a = t["codebook"]["offset"]
        book += [np.float32(t["unit"]).tobytes(), raw[a : a + 32].tobytes()]
    (PHONE / "grams.book").write_bytes(b"".join(book))


def finer(limit=0.01):
    """words.finer: what words.q8 misses, in steps of 1/254, for the words that it gets wrong by more than `limit`. These
    have one channel far larger than the others. First comes i32 [words], the row of each word or -1."""
    q = np.memmap(PHONE / "words.q8", np.int8, "r").reshape(-1, H)
    scales = np.fromfile(PHONE / "words.scale", "<f2").astype(np.float32)[:, None]
    first, places, rows = 0, [], []
    for piece in whole.embedding():
        w = whole.wide(piece).reshape(-1, H)
        some = slice(first, first + len(w))
        off = w / scales[some] - q[some]
        error = np.sqrt((off * off).sum(1) / np.maximum(((w / scales[some]) ** 2).sum(1), 1e-30))
        places.append(error > limit)
        rows.append(np.clip(np.round(off[error > limit] * 254), -127, 127).astype(np.int8))
        first += len(w)
    bad = np.concatenate(places)
    at = np.where(bad, np.cumsum(bad) - 1, -1).astype("<i4")
    (PHONE / "words.finer").write_bytes(at.tobytes() + np.concatenate(rows).tobytes())
    print(f"{bad.sum()} of {len(bad)} words have a finer row")


def drafter(nets=True):
    """draft.net and draft.plan. short.words is u32 [65536], the word of each score. links.before has 256 INT8 values for
    every word as the one before, then all FP16 row scales, and links.after the same for every word as the next. The CPU
    scores the words of the text that are not in the list: said.rows has i32 [words], the row of each word or -1, then for
    each row FP32 scales and biases, and said.q8 the INT8 rows of the matrix that gives the scores."""
    import draft

    for past, name in ((SPAN, "draft"), (LONG, "draft.long")):
        if nets:
            draft.network(NETS / "draft", PHONE / f"{name}.net", past)
        (PHONE / f"{name}.plan").write_text(draft.plan(past))
    some = draft.short()
    some.astype("<u4").tofile(PHONE / "short.words")
    w = draft.Weights()
    q, s, bias = whole.Ours("outside").held("head")
    rest = np.setdiff1d(np.arange(len(q)), some)
    row = np.full(len(q), -1, "<i4")
    row[rest] = np.arange(len(rest))
    (PHONE / "said.rows").write_bytes(row.tobytes() + s[rest].astype("<f4").tobytes() + bias[rest].astype("<f4").tobytes())
    q[rest].tofile(PHONE / "said.q8")
    for name in ("predecessor", "successor"):
        rows = w[f"candidate_selector.{name}_codebook"]
        s = np.maximum(np.abs(rows).max(1, keepdims=True) / 127, 6e-8).astype(np.float16)
        q = np.clip(np.round(rows / s), -127, 127).astype(np.int8)
        (PHONE / {"predecessor": "links.before", "successor": "links.after"}[name]).write_bytes(q.tobytes() + s.tobytes())


def main(mode, *args):
    if mode == "nets":
        nets([int(a) for a in args])
    elif mode == "draft":
        drafter(args != ["words"])
    elif mode == "experts":
        experts(*args)
    elif mode in ("words", "finer"):
        globals()[mode]()
    else:
        files = {f.name: f.stat().st_size for f in PHONE.iterdir()}
        print(
            json.dumps({k: v for k, v in files.items() if not k[0].isdigit()}, indent=1)
        )
        print(f"{len(files)} files, {sum(files.values()) / 2**30:.2f} GiB")


if __name__ == "__main__":
    if sys.argv[1:2] not in (["nets"], ["draft"], ["experts"], ["words"], ["finer"], ["check"]):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
