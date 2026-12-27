"""The drafter: DFlash2, a small network that guesses the next seven words at once. The reference for the phone's version.

usage: python npu/draft.py record          what the drafter sees in the texts, from whole.py with our weights
       python npu/draft.py accept [WIDTH...]  tokens a pass when WIDTH tokens are checked at a time, for each reply
       python npu/draft.py convert         every matrix below 4 bits, for the phone
       python npu/draft.py ours [WIDTH...]    the same as accept with those and only the words of `short` and of the text
       python npu/draft.py trial [ROUNDS]     the network on the phone against exact arithmetic with the same weights

The weights are RadixArk/Qwen4-35B-A3B-Dflash2, 395 million in BF16, in build/npu/model/draft. The replies come from the
phone (build/npu/model/draft/replies), so what follows each word is what the phone chose itself.

Five layers read the target's mixed streams at the start of layers 20, 24, 28, 32 and 36 for all earlier tokens. A block of
eight rows holds the last word and seven masks. Row i gives 16 candidates for the i-th next word, and a selector picks one
of them after the other, given the word before.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import huffman
import numpy as np
import spread
import whole
from whole import H, rms, silu, wide

FOLDER = whole.FOLDER / "draft"
REPLIES, SEEN, HELD_IN = FOLDER / "replies", FOLDER / "seen", FOLDER / "ours"
LAYERS, HEADS, PAIR, DIM, INNER, GROUP, BLOCK, RANK, TOP, MASK, WINDOW = 5, 16, 2, 128, 6144, 16, 8, 256, 16, 248077, 2048  # fmt: skip

ROWS, PAST, HELD = 8, 1024, 16  # On the phone: rows of a block, tokens in the cache, and what the residual is divided by.
CALIBRATION = ("code", "danish", "email", "previous", "rain")  # Replies that `convert` learns from. The others are a test.
LISTED, PARTS = 65536, 4  # Words that a draft may use besides those that the text has said, and matrices that score them.


class Weights:
    def __init__(self, name="RadixArk"):
        path = FOLDER / f"{name}.safetensors"
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            self.index = json.loads(f.read(size))
        self.raw = np.memmap(path, np.uint8, "r", 8 + size)

    @whole.once
    def __getitem__(self, name):
        t = self.index[f"{name}.weight" if f"{name}.weight" in self.index else name]
        a, b = t["data_offsets"]
        return wide(self.raw[a:b].view("<u2")).reshape(t["shape"])

    def rows(self, name, at):
        """Some rows of a large table."""
        t = self.index[f"{name}.weight" if f"{name}.weight" in self.index else name]
        a, b = t["data_offsets"]
        return wide(self.raw[a:b].view("<u2").reshape(t["shape"])[at])

    @whole.once
    def matrix(self, short):
        """A large matrix in the form that the phone has, with the factors that belong to its input."""
        n, _, kind = short.partition(".")
        own = f"layers.{n}"
        if short == "known":  # Keys, then values, of every layer for the tokens so far.
            both = [self[f"layers.{i}.self_attn.{a}_proj"] for a in "kv" for i in range(LAYERS)]
            return np.concatenate(both) * self["hidden_norm"] * np.float32(H**0.5)
        if kind == "qkv":
            return np.concatenate([self[f"{own}.self_attn.{a}_proj"] for a in "qkv"])
        return self[
            {
                "fc": "fc",
                "select": "candidate_selector.hidden_projection",
                "first": f"{own}.attention_conv.kernel_projection",
                "second": f"{own}.mlp_conv.kernel_projection",
                "out": f"{own}.self_attn.o_proj",
                "gate": f"{own}.mlp.gate_proj",
                "up": f"{own}.mlp.up_proj",
                "down": f"{own}.mlp.down_proj",
            }[kind or short]
        ]

    bias = staticmethod(lambda short: 0)
    seen = None  # A `Seen` of spread.py here notes every matrix's inputs.

    def product(self, short, x):
        if self.seen is not None:
            flat = x.reshape(-1, x.shape[-1])
            self.seen.add(short, flat, np.ones(len(flat), bool))
        return x @ self.matrix(short).T + self.bias(short)


MATRICES = ("fc", "known", "select", *(f"{n}.{k}" for n in range(LAYERS) for k in ("first", "qkv", "out", "second", "gate", "up", "down")))  # fmt: skip


class Held(Weights):
    """What the phone holds."""

    @whole.once
    def held(self, short):
        with np.load(HELD_IN / f"{short}.npz") as f:
            return f["q"], f["s"].astype(np.float32) * np.float32(whole.UNIT), f["bias"]

    @whole.once
    def matrix(self, short):
        q, s, _ = self.held(short)
        return q * s

    def bias(self, short):
        return self.held(short)[2]


def turn(x, places):
    """Rotary positions: channel i with channel i + 64. x is [..., place, 128]."""
    angle = np.asarray(places)[..., None] * 1e7 ** (-np.arange(0, DIM, 2) / DIM)
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    a, b = x[..., : DIM // 2], x[..., DIM // 2 :]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)


def context(w, taps):
    """Keys and values of every earlier token, for each layer: [head, token, 128]. taps are [token, 5, H]."""
    x = rms(w.product("fc", taps.reshape(len(taps), -1))) / np.float32(H**0.5)
    both = w.product("known", x).reshape(len(x), 2, LAYERS, PAIR, DIM).transpose(1, 2, 3, 0, 4)
    return [
        (turn(rms(k, w[f"layers.{n}.self_attn.k_norm"]), np.arange(len(x))), v) for n, (k, v) in enumerate(zip(*both))
    ]


def mixed(x, dyn, base):
    """The two-tap convolution along the block. x is [block, row, H], dyn [block, row, 256], base [2, H]."""
    both = np.repeat(dyn.reshape(*dyn.shape[:2], 2, -1), GROUP, -1) + base
    before = np.concatenate([np.zeros_like(x[:, :1]), x[:, :-1]], 1)
    return both[:, :, 0] * x + both[:, :, 1] * before


def drafts(w, known, anchors, places, width=BLOCK, causal=False, embed=whole.embed):
    """What the network says about the words after each anchor: [block, width - 1, H], normalised."""
    ids = np.full((len(anchors), width), MASK)
    ids[:, 0] = anchors
    h = embed(ids.reshape(-1)).reshape(*ids.shape, H)
    at = np.asarray(places)[:, None] + np.arange(width)
    for n in range(LAYERS):
        own = f"layers.{n}"
        x = rms(h, w[f"{own}.input_layernorm"])
        dyn, base = w.product(f"{n}.first", x), w[f"{own}.attention_conv.base_kernel"]
        x = mixed(x, dyn[..., : 2 * H // GROUP], base[0])
        rows = w.product(f"{n}.qkv", x).reshape(*ids.shape, -1, DIM).transpose(2, 0, 1, 3)  # [head, block, row, 128]
        q, k, v = rows[:HEADS], rows[HEADS : HEADS + PAIR], rows[HEADS + PAIR :]
        q, k = (turn(rms(a, w[f"{own}.self_attn.{b}_norm"]), at) for a, b in ((q, "q"), (k, "k")))
        keys, values = known[n]
        out = np.empty_like(q)
        for g in range(PAIR):
            mine = slice(g * HEADS // PAIR, (g + 1) * HEADS // PAIR)
            old = q[mine] @ keys[g].T  # [8, block, row, token]
            old[:, np.arange(keys.shape[1]) >= np.asarray(places)[:, None, None] + np.zeros((1, width, 1), int)] = -np.inf
            new = q[mine] @ k[g].transpose(0, 2, 1)
            if causal:
                new[..., np.triu(np.ones((width, width), bool), 1)] = -np.inf
            score = np.concatenate([old, new], -1) / DIM**0.5
            share = np.exp(score - score.max(-1, keepdims=True))
            share /= share.sum(-1, keepdims=True)
            out[mine] = share[..., : keys.shape[1]] @ values[g] + share[..., keys.shape[1] :] @ v[g]
        x = w.product(f"{n}.out", out.transpose(1, 2, 0, 3).reshape(*ids.shape, -1))
        h = h + mixed(x, dyn[..., 2 * H // GROUP :], base[1])
        x = rms(h, w[f"{own}.post_attention_layernorm"])
        dyn, base = w.product(f"{n}.second", x), w[f"{own}.mlp_conv.base_kernel"]
        x = mixed(x, dyn[..., : 2 * H // GROUP], base[0])
        x = w.product(f"{n}.down", silu(w.product(f"{n}.gate", x)) * w.product(f"{n}.up", x))
        h = h + mixed(x, dyn[..., 2 * H // GROUP :], base[1])
    return rms(h, w["norm"])[:, 1:]


def pick(w, hidden, anchors, head, words=None):
    """The selector's walk. head is (matrix, bias) of the target's word scores, or its (integers, scales, bias), `words` the
    only words that it may use."""
    shape, flat = hidden.shape[:2], hidden.reshape(-1, H)
    score = np.empty((len(flat), TOP), np.float32)
    best = np.empty((len(flat), TOP), np.int64)
    some = slice(None) if words is None else words
    rows, shift = head[0][some] if len(head) == 2 else head[0][some] * head[1][some], head[-1][some]
    for i in range(0, len(flat), 64):
        s = flat[i : i + 64] @ rows.T + shift
        top = np.argpartition(-s, TOP, 1)[:, :TOP]
        score[i : i + 64], best[i : i + 64] = np.take_along_axis(s, top, 1), top if words is None else words[top]
    score, best = score.reshape(*shape, TOP), best.reshape(*shape, TOP)
    low = w.product("select", hidden)
    before, out, sure = np.asarray(anchors), [], []
    for i in range(shape[1]):
        left = w.rows("candidate_selector.predecessor_codebook", before) * low[:, i]
        right = w.rows("candidate_selector.successor_codebook", best[:, i].reshape(-1)).reshape(-1, TOP, RANK)
        s = score[:, i] + (right @ left[:, :, None])[..., 0]
        k = s.argmax(1)
        before = np.take_along_axis(best[:, i], k[:, None], 1)[:, 0]
        p = np.exp(s - s.max(1, keepdims=True))
        out.append(before), sure.append(1 / p.sum(1))
    return np.stack(out, 1), np.stack(sure, 1)


def texts():
    """{name: (prompt, reply)} of the phone's own replies, and the calibration texts."""
    out = {}
    for f in sorted(REPLIES.glob("*.json")):
        d = json.loads(f.read_text())
        out[f.stem] = d["prompt"], d["reply"]
    for name, t in whole.texts().items():
        if name in whole.CALIBRATION:
            out[f"{name}.calibration"] = t["prompt"], t["reply"]
    return out


def record():
    """The drafter's input for every token, with our weights in the target: [token, 5, H] for each text without it."""
    SEEN.mkdir(exist_ok=True)
    data, start = {k: a + b for k, (a, b) in texts().items() if not (SEEN / f"{k}.npy").exists()}, time.time()
    run = whole.Pass(list(data.values()))
    run.taps = []
    r = np.repeat(whole.embed_ours(np.concatenate(run.texts))[:, None], whole.STREAMS, 1)
    for w in whole.ready(whole.Ours, range(max(whole.TAPS) + 1)):
        r = run.layer(w, r)
        print(f"layer {w.layer}, {time.time() - start:.0f} s", flush=True)
    for name, part in zip(data, run.slices()):
        np.save(SEEN / f"{name}.npy", np.stack([t[part] for t in run.taps], 1).astype(np.float16))


def follow(guess, ids, first, width):
    """Tokens written and passes needed, if `width` tokens are checked at a time. guess[p] follows the word at p."""
    at, passes = first, 0
    while at < len(ids) - 1:
        right = 0
        while right < width - 1 and at + 1 + right < len(ids) and guess[at - first][right] == ids[at + 1 + right]:
            right += 1
        at, passes = at + 1 + right, passes + 1
    return min(at, len(ids) - 1) - first, passes


def hidden_of(name, make, **how):
    """The network's own output after every word of a reply, kept on disk. [word, 7, H]."""
    tag = "-".join([make if isinstance(make, str) else type(make).__name__, *(f"{k}{v}" for k, v in how.items())])
    path = SEEN / f"{name}.{tag}.npy"
    prompt, reply = texts()[name]
    ids, places = np.array(prompt + reply), np.arange(len(prompt), len(prompt) + len(reply) - 1)
    if not path.exists():
        w = Weights(make) if isinstance(make, str) else make
        known = context(w, np.load(SEEN / f"{name}.npy").astype(np.float32))
        np.save(path, drafts(w, known, ids[places], places, **how).astype(np.float16))
    return ids, places, np.load(path).astype(np.float32)


def accept(widths, make="RadixArk", words=None, known=True, only=None, **how):
    """`words` are the only ones that a draft may use, besides those in the prompt if `known`."""
    w, outside, total = Weights(make) if isinstance(make, str) else make, whole.Ours("outside"), {}
    head = outside.held("head")  # Unpacked, all of it would take 2 GB.
    for name in only or [n for n in texts() if not n.endswith("calibration")]:
        ids, places, hidden = hidden_of(name, make, **how)
        some = words if words is None or not known else np.union1d(words, ids[: places[0] + 1])
        guess, _ = pick(w, hidden, ids[places], head, some)
        line = f"{name:10}"
        for n in widths:
            got = follow(guess, ids, places[0], n)
            total[n] = np.add(total.get(n, 0), got)
            line += f"  {n}: {got[0] / got[1]:.2f}"
        print(line, flush=True)
    print("all       " + "".join(f"  {n}: {a / b:.2f}" for n, (a, b) in total.items()))


def short():
    """The words that a draft may use whatever the text: the usual ones, then those with the lowest numbers."""
    first = usual()
    return np.concatenate([first, np.setdiff1d(np.arange(248320), first)[: LISTED - len(first)]])


def usual():
    """The 24,576 words that texts use most often. From the CPU engine's version of the drafter."""
    raw = Path(whole.TABLE).with_name("qwen4-35b-dflash2-tarkh-v2.5.pack").read_bytes()
    size = int.from_bytes(raw[8:12], "little")
    found = re.search(rb"^t shortlist_ids u32 1 (\d+) (\d+)", raw[12 : 12 + size], re.MULTILINE)
    count, at = map(int, found.groups())
    return np.sort(np.frombuffer(raw, "<u4", count, 12 + size + at)).astype(np.int64)


RECIPE = (0.45, 0)  # As in spread.py. This comes to 3.4 bits. With fewer the drafter guesses worse, and more do not help.


def fitted(name, gram, mean):
    """One matrix as integers, row scales and a bias that takes out the mean error."""
    w = Weights().matrix(name)
    q, s, count = spread.spread(w, spread.factor(gram), *RECIPE, top=7, escape=8)
    held = (s / whole.UNIT).astype(np.float16)
    bias = w @ mean - (q @ mean) * held.reshape(-1).astype(np.float32) * np.float32(whole.UNIT)
    np.savez(HELD_IN / f"{name}.npz", q=q, s=held, bias=bias.astype(np.float32))
    return name, q.size, huffman.cost(count, 8)


def convert():
    (HELD_IN).mkdir(exist_ok=True)
    w, data = Weights(), texts()
    w.seen = seen = spread.Seen()
    for name in (n for n in data if n.endswith("calibration") or n in CALIBRATION):
        prompt, reply = data[name]
        ids, taps = np.array(prompt + reply), np.load(SEEN / f"{name}.npy").astype(np.float32)
        places = np.arange(len(prompt), len(ids) - 1)[::2]
        w.product("select", drafts(w, context(w, taps), ids[places], places, ROWS))
    seen.done()
    if set(seen.grams) != set(MATRICES):
        raise ValueError("Some matrix was not used")
    done = []
    for name in MATRICES:
        done.append(fitted(name, seen.grams.pop(name), seen.means[name].astype(np.float32)))
        print(f"{name}: {done[-1][2]:.2f} bits", flush=True)
    size = sum(n for _, n, _ in done)
    print(f"{size / 1e6:.0f} million weights at {sum(n * b for _, n, b in done) / size:.2f} bits")


def constants(folder):
    """What layer.cpp needs to build the network."""
    folder.mkdir(parents=True, exist_ok=True)
    w, root = Held(), np.float32(H**0.5)
    put = lambda name, a: np.asarray(a, np.float32).astype(np.float16).tofile(folder / f"{name}.f16")

    def large(name, q, s, bias):
        scale = (s / whole.UNIT).astype(np.float16)
        q.tofile(folder / f"{name}.q4"), put(f"{name}.scale", scale / (HELD if name[2:] in ("out", "down") else 1))
        put(f"{name}.bias", bias / scale[:, 0].astype(np.float32))

    for name in MATRICES:
        large(name, *w.held(name))
    for k, some in enumerate(np.split(short(), PARTS)):
        large(f"short{k}", *(a[some] for a in whole.Ours("outside").held("head")))
    put("masks", whole.embed_ours([MASK] * (ROWS - 1)) / HELD), put("norm", w["norm"] * root)
    k_norm = [w[f"layers.{n}.self_attn.k_norm"] for n in range(LAYERS)]
    put("known.gain", np.repeat(np.stack(k_norm), PAIR, 0) * DIM**0.5)
    for n in range(LAYERS):
        own = f"layers.{n}"
        put(f"{n}.norm1", w[f"{own}.input_layernorm"] * root), put(f"{n}.norm2", w[f"{own}.post_attention_layernorm"] * root)
        q = w[f"{own}.self_attn.q_norm"]  # The root of 128 in the scores' divisor cancels.
        put(f"{n}.gain", np.concatenate([np.tile(q, (HEADS, 1)), np.tile(k_norm[n] * DIM**0.5, (PAIR, 1))]))
        for k, name in enumerate(("attention_conv", "attention_conv", "mlp_conv", "mlp_conv")):
            put(f"{n}.base{k + 1}", w[f"{own}.{name}.base_kernel"][k % 2])


def network(folder, out, past=PAST):
    import compact

    constants(folder)
    made = compact.network("draft", ROWS, "phone", f"{compact.SMALL} {compact.CORES}", folder, CONTEXT=str(past), SPLIT="8")
    made.replace(out)
    for f in folder.iterdir():
        f.unlink()


def plan(past=PAST):
    """The buffers of the network in the order of its inputs and outputs. Rows of `known` are heads of all layers."""
    b, lines = ROWS, [("in", f"tap{k}", 0, 2 * H * ROWS) for k in range(LAYERS)]
    lines += [("in", "anchor", 0, 2 * H), ("in", "masked", 0, 2 * PAIR * 8 * b * (past + 2 * b))]
    for name, rows in (("turns.old", LAYERS * PAIR), ("turns.new", HEADS + PAIR)):
        size = 2 * b * rows * DIM
        lines += [("in", name, 0, size), ("in", name, size, size)]
    size = 2 * PAIR * past * DIM
    lines += [("in", "memory", (2 * n + k) * size, size) for n in range(LAYERS) for k in range(2)]
    size = 2 * LAYERS * PAIR * b * DIM
    lines += [("out", "select", 0, 2 * (b - 1) * RANK), ("out", "thought", 0, 2 * (b - 1) * H)]
    part = 2 * (b - 1) * LISTED // PARTS
    lines += [("out", "guesses", k * part, part) for k in range(PARTS)]
    lines += [("out", "learned", 0, size), ("out", "learned", size, size)]
    return "".join(f"{a} {n} {at} {size}\n" for a, n, at, size in lines)


def angles(places, rows):
    """Cosines, then sines, of these positions, each for `rows` rows of 128 channels."""
    angle = np.repeat(np.asarray(places), rows)[:, None] * 1e7 ** (-np.arange(0, DIM, 2) / DIM)
    return np.stack([np.tile(f(angle), 2) for f in (np.cos, np.sin)])


def trial(rounds=60, name="trip", at=60, new=3):
    """Draft after word `at` of a reply, when `new` tokens are not in the cache yet."""
    import layer_trial
    from layer import compare

    w, folder = Held(), FOLDER / "trial"
    prompt, reply = texts()[name]
    ids, place = np.array(prompt + reply), len(prompt) + at
    taps = np.load(SEEN / f"{name}.npy")[:place].astype(np.float32)
    known, first = context(w, taps), place - new
    network(folder, FOLDER / "draft.net")
    put = lambda n, a: (folder / n).write_bytes(np.asarray(a).astype(np.float16).tobytes())
    for k in range(LAYERS):
        put(f"tap{k}", np.pad(taps[first:, k], ((0, ROWS - new), (0, 0)), constant_values=1))
    put("anchor", whole.embed_ours(ids[place : place + 1]) / HELD)
    seen = np.concatenate([np.arange(PAST) < first, np.arange(ROWS) < new, np.ones(ROWS, bool)])
    put("masked", np.tile(np.where(seen, 0, -1000), (PAIR * 8 * ROWS, 1)))
    put("turns.old", angles(first + np.arange(ROWS), LAYERS * PAIR))
    put("turns.new", angles(place + np.arange(ROWS), HEADS + PAIR))
    memory = np.zeros((LAYERS, 2, PAIR, PAST, DIM), np.float32)
    for n, both in enumerate(known):
        for k in range(2):
            memory[n, k, :, :first] = both[k][:, :first]
    put("memory", memory)
    (folder / "draft.plan").write_text(plan())
    layer_trial.OUT.mkdir(exist_ok=True)
    files = [Path("build/npu/push/layer"), FOLDER / "draft.net", *folder.iterdir()]
    outs = ["select", "thought", "guesses", "learned"]
    layer_trial.visit(files, [f"run draft.net draft.plan {rounds}"], [f"{n}.out" for n in outs], layer_trial.OUT)
    got = [np.fromfile(layer_trial.OUT / f"{n}.out", "<f2").astype(np.float32) for n in outs]
    hidden = drafts(w, known, ids[place : place + 1], [place], ROWS, embed=whole.embed_ours)[0]
    outside, some = whole.Ours("outside"), short()
    want = [
        w.product("select", hidden),
        hidden,
        hidden @ outside.matrix("head")[some].T + outside.bias("head")[some],
        np.stack([np.stack([both[k][:, first:] for both in known]) for k in range(2)]).reshape(2, LAYERS * PAIR, new, DIM),
    ]
    got[2] = got[2].reshape(PARTS, ROWS - 1, -1).transpose(1, 0, 2).reshape(ROWS - 1, -1)
    got[3] = got[3].reshape(2, LAYERS * PAIR, ROWS, DIM)[:, :, :new]
    for n, g, a in zip(outs, got, want):
        print(f"{n}: error {compare(g.reshape(a.shape), a):.2g}")
    best = [some[g.reshape(ROWS - 1, -1).argmax(1)].tolist() for g in (got[2], want[2])]
    print("first choices on the phone", best[0], "exact", best[1], "the text", ids[place + 1 : place + ROWS].tolist())


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or ["help"]
    if mode == "record":
        record()
    elif mode == "accept":
        accept([int(a) for a in args] or [2, 3, 4, 5, 6, 8])
    elif mode == "convert":
        convert()
    elif mode == "trial":
        trial(*map(int, args))
    elif mode == "ours":
        accept([int(a) for a in args] or [4, 6, 8], Held(), short())
    else:
        raise SystemExit(__doc__)
