"""All 40 layers of Qwen4 on this machine, one layer at a time over whole texts. The reference for the joined model.

usage: python npu/whole.py original         the original weights: how well they predict the texts, and what the
                                            conversion needs, which is the mean input of every matrix and expert counts
       python npu/whole.py ours             the weights that convert.py wrote, against the original ones

Add `judge` to compare the results of the last run again. The texts are prompts with replies of the CPU engine, as token numbers in build/npu/model/texts.json. Five of them are
for calibration only. Results are for the other four. Every token uses eight experts, as on the phone.
"""

import functools
import itertools
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model
import numpy as np
from native import library, pointer
from original import PARTS

FOLDER = Path("build/npu/model")
# Which of our weights to use: `ours` from convert.py, unless WEIGHTS in the environment names another, such as `spread`.
# Experts can come from several folders, as they have several forms on the phone: EXPERTS="ours:40,spread2:128,tiny" takes the
# 40 of a layer that chats use most from the first, up to the 128th from the second and the others from the third.
OURS, MEANS = FOLDER / os.environ.get("WEIGHTS", "ours"), FOLDER / "means"
FORMS = [(name, int(until or 256)) for name, _, until in (part.partition(":") for part in os.environ.get("EXPERTS", "").split(",") if part)]
LAYERS, H, STREAMS, WIDE, PAIR, HEADS, DIM = 40, 2048, 4, 256, 2, 16, 128
EACH, ROWS, VALUES, KEYS = HEADS // PAIR, PAIR * (HEADS // PAIR + 1), 32, 16
EPS, UNIT, EOS = 1e-6, 1 / 64, 248044
CHOSEN = int(os.environ.get("TOP", 8))  # Experts a token, as Qwen made the model and as `TOP` in chat.cpp. Until 25 December both had 6.
UNPACK = ThreadPoolExecutor(6)
BUDGET, INDEX = 2048, 128  # How many earlier tokens attention looks at, and the size of the keys by which it chooses them.
SPARSE = bool(int(os.environ.get("SPARSE", 1)))  # The phone looks at all of them.
TAPS = (20, 24, 28, 32, 36)  # The drafter sees the mixed streams that these layers start from.
CALIBRATION = ("repairs", "database", "chinese", "recipe", "train")
TABLE = Path(os.environ.get("TABLE", "build/npu/model/tarkh/qwen4_ple.tarkh"))  # From RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2.
MIX = {
    f"{short}.{way}": f"{short}_hyper_connection.input_mix_weight_{way}"
    for short in ("attn", "mlp")
    for way in ("down", "up")
}
SHARED = {f"shared.{n}": f"mlp.shared_expert.{n}_proj" for n in ("gate", "up", "down")}
DELTA = {
    "delta.qkv": "linear_attn.in_proj_qkv",
    "delta.z": "linear_attn.in_proj_z",
    "delta.out": "linear_attn.out_proj",
}
ATTENTION = {"attention.in": None, "attention.out": "self_attn.o_proj"}
WORDS = {"ple.key": "ple.key_proj", "ple.value": "ple.value_proj"}
OUTSIDE = {
    "final.down": "hyper_connection_mixer.input_mix_weight_down",
    "final.up": "hyper_connection_mixer.input_mix_weight_up",
    "head": "lm_head",
}
ROWS_OF = {
    "input_mix_weight_down": 256,
    "input_mix_weight_up": STREAMS * H,
    "block_inject_weight": STREAMS,
    "hc_norm": STREAMS,
    "conv1d": None,
    "shared_expert_gate": 1,
}


def full(layer):
    """Whether a layer has attention in place of DeltaNet."""
    return layer % 4 == 3


def matrices(layer):
    """{short name: original name} of the large matrices of a layer, or of what follows the last one."""
    if layer == "outside":
        return OUTSIDE
    return (
        MIX
        | SHARED
        | (ATTENTION if full(layer) else DELTA)
        | (WORDS if layer == 1 else {})
    )


def wide(raw):
    """BF16 to float32."""
    return (np.asarray(raw).astype(np.uint32) << 16).view(np.float32)


def once(method):
    """Remember a method's results in its object, so that they go when a layer is done."""

    @functools.wraps(method)
    def wrapped(self, name):
        known = self.__dict__.setdefault("known", {})
        if (method.__name__, type(self), name) not in known:
            known[method.__name__, type(self), name] = method(self, name)
        return known[method.__name__, type(self), name]

    return wrapped


class Original:
    def __init__(self, layer):
        self.layer, self.folder = layer, FOLDER / str(layer)

    def tensor(self, name, rows=None):
        path = self.folder / f"{name}.weight"
        if not path.exists():
            path = self.folder / name
        if path.exists():
            raw = np.fromfile(path, "<u2")
        else:
            raw = np.concatenate(
                [
                    np.fromfile(p, "<u2")
                    for p in sorted(self.folder.glob(f"{path.name}*.[0-9][0-9]"))
                ]
            )
        w = wide(raw)
        return w.reshape(rows, -1) if rows else w

    @once
    def small(self, name):
        return self.tensor(name, ROWS_OF.get(name.split(".")[-1]))

    @once
    def matrix(self, short):
        """A large matrix with its rows in the order of layer.cpp, with constant factors that belong to its input."""
        if short == "attention.in":
            q = self.tensor("self_attn.q_proj", HEADS * WIDE * 2).reshape(
                HEADS, 2, WIDE, H
            )
            k, v = (
                self.tensor(f"self_attn.{n}_proj", PAIR * WIDE).reshape(PAIR, WIDE, H)
                for n in "kv"
            )
            groups = [
                np.concatenate([q[EACH * h : EACH * (h + 1), 0], k[h : h + 1]])
                for h in range(PAIR)
            ]
            return np.concatenate([*groups, v, q[:, 1]]).reshape(-1, H)
        cols = {
            "attn.down": 4 * H,
            "mlp.down": 4 * H,
            "final.down": 4 * H,
            "attn.up": 256,
            "mlp.up": 256,
        }
        cols |= {
            "final.up": 256,
            "shared.down": 512,
            "delta.out": VALUES * DIM,
            "attention.out": HEADS * WIDE,
        }
        w = self.tensor(matrices(self.layer)[short]).reshape(-1, cols.get(short, H))
        if short == "delta.out":
            w = w * np.tile(self.small("linear_attn.norm"), VALUES)
        return w

    def bias(self, short):
        return 0

    def expert(self, e):
        """Gate, up and down of one routed expert."""
        chunk, out = 128 << 20, []
        for name, (rows, cols) in PARTS.items():
            size = 2 * rows * cols
            path = self.folder / f"mlp.experts.{name}.{e * size // chunk:02d}"
            raw = np.memmap(path, "<u2", "r", e * size % chunk, (rows, cols))
            out.append(wide(raw))
        return out[0][:512], out[0][512:], out[1]


class Ours(Original):
    """What the NPU holds, from convert.py."""

    @once
    def small(self, name):
        w = self.tensor(name, ROWS_OF.get(name.split(".")[-1]))
        return w.astype(np.float16).astype(np.float32)

    @once
    def held(self, short):
        with np.load(OURS / str(self.layer) / f"{short}.npz") as f:
            return f["q"], f["s"].astype(np.float32) * np.float32(UNIT), f["bias"]

    @once
    def matrix(self, short):
        q, s, _ = self.held(short)
        return q * s

    def bias(self, short):
        return self.held(short)[2]

    def expert(self, e):
        form = next((FOLDER / name for name, until in FORMS if ranks()[self.layer, e] < until), OURS)
        folder = form / str(self.layer)
        both = np.memmap(
            folder / "experts.q4", np.uint8, "r", e * 3 * (H * 256), (3, H * 256)
        )
        scales = np.memmap(
            folder / "experts.scale.f16", "<f2", "r", e * 6144, (3072,)
        ).astype(np.float32) * np.float32(UNIT)
        q = np.empty((3, H * 512), np.int8)
        q[:, ::2], q[:, 1::2] = (
            (both & 15).astype(np.int8) - 8,
            (both >> 4).astype(np.int8) - 8,
        )
        return (
            q[0].reshape(512, H) * scales[:512, None],
            q[1].reshape(512, H) * scales[512:1024, None],
            q[2].reshape(H, 512) * scales[1024:, None],
        )


@functools.lru_cache(None)
def ranks():
    """The place of each expert among those of its layer by how often chats use them, [layer, expert]."""
    return np.argsort(np.fromfile(FOLDER / "phone/experts.order", "<u4").reshape(LAYERS, 256), 1)


def sigmoid(x):
    return 0.5 * (1 + np.tanh(x / 2))


def silu(x):
    return x * sigmoid(x)


def rms(x, gain=1):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * gain


def recur(first, *given):
    """DeltaNet's state update and read for texts that start at `first`, with the state kept in C."""
    given = [np.ascontiguousarray(a, np.float32) for a in given]
    out, at = np.empty_like(given[0]), np.asarray(first, np.int32)
    library("recur").recur(
        len(at) - 1, pointer(at), out.shape[1], *map(pointer, given), pointer(out)
    )
    return out


class Pass:
    """The layers over several texts at once. `rows` of an array are the tokens of all texts, one text after another."""

    def __init__(self, texts):
        self.texts, self.sizes = texts, [len(t) for t in texts]
        self.first = np.cumsum([0, *self.sizes])
        self.seen, self.keep = (
            {},
            np.zeros(self.first[-1], bool),
        )  # Rows whose inputs count for the means.
        self.picks = self.middles = self.taps = None

    def slices(self):
        return [slice(a, b) for a, b in zip(self.first, self.first[1:])]

    def product(self, w, short, x):
        if self.keep.any():
            self.seen[short] = x[self.keep].mean(0)
        return x @ w.matrix(short).T + w.bias(short)

    def mix(self, w, r, block, long, shares=True):
        x = rms(r, 1 + w.small(f"{long}.hc_norm")).reshape(len(r), -1)
        low = silu(self.product(w, f"{block}.down", x / 4))
        gate = sigmoid(self.product(w, f"{block}.up", low))
        share = (
            2 * sigmoid(x / 4 @ w.small(f"{long}.block_inject_weight").T)
            if shares
            else None
        )
        return (x * gate).reshape(r.shape).mean(1), share

    def delta(self, w, x):
        flat, kernel = (
            self.product(w, "delta.qkv", x),
            w.small("linear_attn.conv1d").reshape(-1, 4),
        )
        mixed = kernel[:, 3] * flat
        for part in self.slices():
            for back in (1, 2, 3):
                if part.stop - part.start > back:
                    mixed[part.start + back : part.stop] += (
                        kernel[:, 3 - back] * flat[part.start : part.stop - back]
                    )
        mixed = silu(mixed)
        n = KEYS * DIM
        unit = lambda a: a / np.sqrt((a * a).sum(-1, keepdims=True) + EPS)
        q, k = (
            np.repeat(unit(a.reshape(-1, KEYS, DIM)), 2, 1)
            for a in (mixed[:, :n], mixed[:, n : 2 * n])
        )
        v = mixed[:, 2 * n :].reshape(-1, VALUES, DIM)
        beta = sigmoid(x @ w.small("linear_attn.in_proj_b").reshape(VALUES, H).T)
        z = x @ w.small("linear_attn.in_proj_a").reshape(VALUES, H).T + w.small(
            "linear_attn.dt_bias"
        )
        left = np.exp(-np.exp(w.small("linear_attn.A_log")) * np.logaddexp(0, z))
        y = recur(self.first, q, k, v, left, beta)
        gate = sigmoid(self.product(w, "delta.z", x))
        return self.product(
            w, "delta.out", rms(y / DIM**0.5).reshape(len(x), -1) * gate
        )

    def attention(self, w, x):
        flat, read = (
            self.product(w, "attention.in", x),
            np.empty((len(x), HEADS * WIDE), np.float32),
        )
        for part in self.slices():
            now, count = flat[part], part.stop - part.start
            qk = now[:, : ROWS * WIDE].reshape(count, PAIR, EACH + 1, WIDE)
            q, k = (
                rotate(rms(a, 1 + w.small(f"self_attn.{n}_norm")))
                for a, n in ((qk[:, :, :EACH], "q"), (qk[:, :, EACH], "k"))
            )
            v = now[:, ROWS * WIDE : (ROWS + PAIR) * WIDE].reshape(count, PAIR, WIDE)
            score = (
                q.transpose(1, 2, 0, 3).reshape(PAIR, -1, WIDE)
                @ k.transpose(1, 2, 0)
                / WIDE**0.5
            )
            score = score.reshape(PAIR, EACH, count, count)
            score[..., np.triu(np.ones((count, count), bool), 1)] = -np.inf
            if SPARSE and count > BUDGET:
                score[..., unseen(w, x[part])] = -np.inf
            share = np.exp(score - score.max(-1, keepdims=True))
            share /= share.sum(-1, keepdims=True)
            got = share.reshape(PAIR, -1, count) @ v.transpose(1, 0, 2)
            read[part] = (
                got.reshape(HEADS, count, WIDE).transpose(1, 0, 2).reshape(count, -1)
            )
        gate = sigmoid(flat[:, (ROWS + PAIR) * WIDE :])
        return self.product(w, "attention.out", read * gate)

    def experts(self, w, x):
        score = x @ w.small("mlp.gate").reshape(-1, H).T
        pick = np.argpartition(-score, CHOSEN, 1)[:, :CHOSEN]
        share = np.take_along_axis(score, pick, 1)
        share = np.exp(share - share.max(1, keepdims=True))
        share /= share.sum(1, keepdims=True)
        out = self.product(
            w,
            "shared.down",
            silu(self.product(w, "shared.gate", x)) * self.product(w, "shared.up", x),
        )
        out *= sigmoid(x @ w.small("mlp.shared_expert_gate").T)
        chosen = np.unique(pick).tolist()
        few = itertools.batched(chosen, 32)  # Unpacked, all of them would fill gigabytes.
        weights = (one for some in few for one in UNPACK.map(w.expert, some))
        for e, (gate, up, down) in zip(chosen, weights):
            row, place = np.nonzero(pick == e)
            mine = x[row]
            out[row] += (
                (silu(mine @ gate.T) * (mine @ up.T))
                @ down.T
                * share[row, place][:, None]
            )
        self.picks = pick
        return out

    def words(self, w, r):
        """The n-gram embedding, added to the residual before layer 1."""
        given = np.concatenate([looked_up(t) for t in self.texts])
        key = rms(
            self.product(w, "ple.key", given).reshape(r.shape),
            1 + w.small("ple.norm_key").reshape(4, H),
        )
        query = rms(r, 1 + w.small("ple.norm_query").reshape(4, H))
        s = (key * query).sum(-1, keepdims=True) / H**0.5
        gated = self.product(w, "ple.value", given)[:, None] * sigmoid(
            np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))
        )
        normal = rms(gated, 1 + w.small("ple.norm_conv").reshape(4, H))
        kernel = w.small("ple.conv1d").reshape(4, H, 4)
        mixed = kernel[..., 3] * normal
        for part in self.slices():
            for back in (3, 6, 9):
                if part.stop - part.start > back:
                    mixed[part.start + back : part.stop] += (
                        kernel[..., 3 - back // 3]
                        * normal[part.start : part.stop - back]
                    )
        return r + gated + silu(mixed)

    def layer(self, w, r):
        r, x, share = self.front(w, r)
        return r + share[:, :, None] * self.experts(w, x)[:, None]

    def front(self, w, r):
        """A layer up to its experts: the residual before them, their input, and each stream's share of their result."""
        if w.layer == 1:
            r = self.words(w, r)
        x, share = self.mix(w, r, "attn", "attn_hyper_connection")
        if self.taps is not None and w.layer in TAPS:
            self.taps.append(x)
        block = self.attention(w, x) if full(w.layer) else self.delta(w, x)
        r = r + share[:, :, None] * block[:, None]
        if self.middles is not None:
            self.middles.append(r)
        return (r, *self.mix(w, r, "mlp", "mlp_hyper_connection"))


def unseen(w, x):
    """What each token of a long text does not look at, [token, earlier token]. Qwen4 lets it choose 512 groups of four tokens by
    a small attention of its own, and it always sees the tokens after the last whole group. Up to 2,048 tokens that is all."""
    index, count = "self_attn.indexer", len(x)
    flat = (x @ w.tensor(f"{index}.index_qk_proj", 5 * INDEX).T).reshape(count, 5, INDEX)
    q = rotate(rms(flat[:, :4], 1 + w.small(f"{index}.q_layernorm")))
    whole_groups = count // 4
    k = rms(flat[: 4 * whole_groups, 4].reshape(whole_groups, 4, INDEX).mean(1), 1 + w.small(f"{index}.k_layernorm"))
    k = rotate(np.repeat(k, 4, 0))[::4]  # A group stands where its first token does.
    score = np.maximum(q.transpose(1, 0, 2) @ k.T, 0).sum(0)
    hidden = np.zeros((count, count), bool)
    for t in range(BUDGET, count):
        done = (t + 1) // 4
        if done > BUDGET // 4:
            out = np.argpartition(-score[t, :done], BUDGET // 4)[BUDGET // 4 :]
            hidden[t, (4 * out[:, None] + np.arange(4)).reshape(-1)] = True
    return hidden


def rotate(x):
    """Turn the first 64 channels by the token's position. x is [token, ..., channel]."""
    angle = np.arange(len(x))[:, None] * 1e7 ** (-np.arange(0, 64, 2) / 64)
    c, s = (
        f(angle).astype(np.float32).reshape(len(x), *[1] * (x.ndim - 2), -1)
        for f in (np.cos, np.sin)
    )
    a, b = x[..., :32], x[..., 32:64]
    return np.concatenate([a * c - b * s, a * s + b * c, x[..., 64:]], -1)


@functools.lru_cache(None)
def table():
    """The engine's 2-bit table of n-gram embeddings, and what turns tokens into its rows."""
    with TABLE.open("rb") as f:
        if f.read(8) != b"TARKH001":
            raise ValueError("Not the table of n-grams")
        size = struct.unpack("<Q", f.read(8))[0]
        tensors = json.loads(f.read(size))["tensors"]
    raw = np.memmap(TABLE, np.uint8, "r", 16 + size)
    base = "model.language_model.layers.1.ple.ple_embedding."
    whole = lambda n: np.frombuffer(
        raw[(a := tensors[base + n]["data"])["offset"] : a["offset"] + a["nbytes"]],
        "<i8",
    )
    shards = [tensors[f"{base}ngram_embedding.shard_{i}.weight"] for i in range(128)]
    return (
        raw,
        shards,
        whole("layer_multipliers"),
        whole("ngram_heads_offsets"),
        whole("ngram_heads_vocab_sizes"),
    )


def grams(ids):
    """The 16 rows of the table for each token: eight for the last two tokens and eight for the last three."""
    _, _, times, offsets, sizes = table()
    out = []
    for t in range(len(ids)):
        context, cut = [ids[t]], False
        for back in (1, 2):
            before = ids[t - back] if t >= back else EOS
            cut = cut or before == EOS
            context.append(EOS if cut else before)
        with np.errstate(over="ignore"):
            parts = np.array(context, np.int64) * times
        for n in (2, 3):
            mixed = np.bitwise_xor.reduce(parts[:n])
            heads = slice(8 * (n - 2), 8 * (n - 1))
            out.append(mixed % sizes[heads] + offsets[heads])
    return np.stack(out).reshape(len(ids), 16)


def looked_up(ids):
    raw, shards, *_ = table()
    rows, out = grams(ids), np.empty((len(ids), 16, DIM), np.float32)
    each = shards[0]["shape"][0]
    part = lambda t, key, at, size: raw[
        t[key]["offset"] + at : t[key]["offset"] + at + size
    ]
    for i, row in np.ndenumerate(rows):
        shard, at = shards[row // each], int(row % each)
        code = part(shard, "packed", at // 4 * 128, 128).reshape(2, 4, 16)[:, at % 4]
        book = part(shard, "codebook", 0, 32).view(np.int8).reshape(2, 16)
        pairs = np.stack([code & 15, code >> 4], 1)  # [block of 64, half, pair]
        scale = part(shard, "s_row", 2 * at, 2).view("<f2")[0]
        out[i] = (
            book[:, pairs].transpose(1, 2, 3, 0).reshape(-1)
            * np.float32(scale)
            * np.float32(shard["unit"])
        )
    return out.reshape(len(ids), H)


def texts():
    return json.loads((FOLDER / "texts.json").read_text())


@functools.lru_cache(None)
def embedding():
    return (
        np.memmap(FOLDER / "outside/embed_tokens.weight", "<u2", "r").reshape(-1, H)
        if (FOLDER / "outside/embed_tokens.weight").exists()
        else [
            np.memmap(p, "<u2", "r")
            for p in sorted((FOLDER / "outside").glob("embed_tokens.weight.*"))
        ]
    )


def embed(ids):
    chunk = 128 << 20
    parts = embedding()
    if isinstance(parts, list):
        rows = [parts[i * 2 * H // chunk][i * H % (chunk // 2) :][:H] for i in ids]
        return wide(np.stack(rows))
    return wide(parts[ids])


def embed_ours(ids):
    """The same from the phone's files, which join.py wrote."""
    folder, ids = FOLDER / "phone", np.asarray(ids)
    q = np.memmap(folder / "words.q8", np.int8, "r").reshape(-1, H)
    s = np.fromfile(folder / "words.scale", "<f2")[ids].astype(np.float32)[:, None]
    at = np.fromfile(folder / "words.finer", "<i4", len(q))
    fine = np.memmap(folder / "words.finer", np.int8, "r", 4 * len(q)).reshape(-1, H)
    return (q[ids] + fine[at[ids]] * (at[ids] >= 0)[:, None] / np.float32(254)) * s


def forward(make, name, last=LAYERS):
    """Run everything over all texts. Saves the hidden vectors, and for the original weights also what convert.py needs."""
    data = texts()
    run = Pass([t["prompt"] + t["reply"] for t in data.values()])
    for part, text in zip(run.slices(), data):
        run.keep[part] = text in CALIBRATION and make is Original
    look = embed if make is Original else embed_ours
    r = np.repeat(look(np.concatenate(run.texts))[:, None], STREAMS, 1)
    picks, start = [], time.time()
    MEANS.mkdir(exist_ok=True)
    for n in range(last):
        while any(map(model.lacks, model.jobs({n}))):  # It may still be on its way.
            time.sleep(1)
        run.seen = {}
        r = run.layer(make(n), r)
        picks.append(run.picks)
        if make is Original:
            np.savez(MEANS / f"{n}.npz", **run.seen)
        print(
            f"layer {n}: size {np.sqrt((r * r).mean()):.2f}, {time.time() - start:.0f} s",
            flush=True,
        )
    run.seen = {}
    outside = make("outside")
    hidden, _ = run.mix(outside, r, "final", "hyper_connection_mixer", shares=False)
    if hidden.dtype != np.float32:
        raise TypeError("Something made the arithmetic float64, which is slow")
    if make is Original:
        run.seen["head"] = hidden[run.keep].mean(0)
        np.savez(MEANS / "outside.npz", **run.seen)
    np.savez(FOLDER / f"hidden-{name}.npz", hidden=hidden, picks=np.stack(picks))
    return hidden


def ready(make, layers, ahead=4):
    """The weights of each layer in turn. Threads unpack the large matrices of the next few meanwhile."""
    waiting, layers = [], iter(layers)
    while True:
        for n in itertools.islice(layers, ahead - len(waiting)):
            w = make(n)
            waiting.append((w, [UNPACK.submit(w.matrix, short) for short in matrices(n)]))
        if not waiting:
            return
        w, parts = waiting.pop(0)
        for part in parts:
            part.result()
        yield w


def follow(ids):
    """The first choice after every token of a text with our weights, the lead over the next one, and the residual in the
    middle of every layer. For comparison with the phone."""
    run = Pass([ids])
    run.middles = []
    r = np.repeat(embed_ours(ids)[:, None], STREAMS, 1)
    weights = ready(Ours, [*range(LAYERS), "outside"])
    for w in itertools.islice(weights, LAYERS):
        r = run.layer(w, r)
    outside = next(weights)
    hidden, _ = run.mix(outside, r, "final", "hyper_connection_mixer", shares=False)
    score = hidden @ outside.matrix("head").T + outside.bias("head")
    top = np.sort(np.partition(score, -2, 1)[:, -2:], 1)
    return score.argmax(1), top[:, 1] - top[:, 0], np.stack(run.middles)


def judge(name, make):
    """Compare the predictions of two sets of weights over the replies."""
    data, first, rows = texts(), 0, []
    with (
        np.load(FOLDER / f"hidden-{name}.npz") as f,
        np.load(FOLDER / "hidden-original.npz") as g,
    ):
        hidden, true = (a["hidden"].astype(np.float32) for a in (f, g))
    head, base = make("outside"), Original("outside")
    for text, t in data.items():
        ids = np.array(t["prompt"] + t["reply"])
        at = first + np.arange(len(t["prompt"]) - 1, len(ids) - 1)
        first += len(ids)
        logs = []
        for h, w in ((hidden, head), (true, base)):
            y = h[at] @ w.matrix("head").T + w.bias("head")
            y -= y.max(1, keepdims=True)
            logs.append(y - np.log(np.exp(y).sum(1, keepdims=True)))
        ours, real = logs
        want = ids[len(t["prompt"]) :]
        rows.append((text in CALIBRATION, len(at), -ours[np.arange(len(at)), want].mean(), -real[np.arange(len(at)), want].mean(),
                     (ours.argmax(1) == real.argmax(1)).mean(), (np.exp(real) * (real - ours)).sum(1).mean(), (ours.argmax(1) == want).mean()))  # fmt: skip
        print(f"{text:9} {'calibration' if rows[-1][0] else 'test':11} {len(at):4} tokens: loss {rows[-1][2]:.3f}, original "
              f"{rows[-1][3]:.3f}, same first choice {rows[-1][4]:.1%}, divergence {rows[-1][5]:.3f}, the reply's token first {rows[-1][6]:.1%}")  # fmt: skip
    for kind in (True, False):
        mine = np.array([r[1:] for r in rows if r[0] == kind])
        mean = (mine[:, 1:] * mine[:, :1]).sum(0) / mine[:, 0].sum()
        print(
            f"{'calibration' if kind else 'test'}: loss {mean[0]:.3f} against {mean[1]:.3f}, same first choice {mean[2]:.1%}, divergence {mean[3]:.3f}"
        )


if __name__ == "__main__":
    if sys.argv[1:2] not in (["original"], ["ours"]) or sys.argv[2:] not in (
        [],
        ["judge"],
    ):
        raise SystemExit(__doc__)
    kind = Original if sys.argv[1] == "original" else Ours
    if not sys.argv[2:]:
        forward(kind, sys.argv[1])
    judge(sys.argv[1], kind)
