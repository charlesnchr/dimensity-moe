"""One of the ten attention layers, with its original weights below 4 bits, against exact arithmetic.

usage: python npu/attention.py fetch         download layer 19, 1.7 GB
       python npu/attention.py constants     write its weights for the NPU
       python npu/attention.py quality       compare this reference with the engine, and what the weights cost
       python npu/attention.py run PART,TOKENS,CONTEXT...
       python npu/attention.py make PART,TOKENS,CONTEXT...   only compile

Run `python npu/capture.py attention` first. It records the residual of layer 19 for every token of a real prompt, from
which this file works out the keys and values of all earlier tokens. PART is attention, full, looks or turn:N of layer.cpp.
turn:N runs experts and the shared expert of layer 20 and then the front of layer 19, because the experts of layer 19
were not converted. Up to 2,048 tokens Qwen attends to all of them, and that is what is tested. Beyond that it picks.
"""

import functools
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import compact
import layer as exact
import layer_trial as trial
import numpy as np

LAYER, HEADS, PAIR, WIDE, TURNED, THETA = 19, 16, 2, 256, 64, 1e7
EACH, ROWS = HEADS // PAIR, PAIR * (HEADS // PAIR + 1)
WEIGHTS, FOLDER = Path("build/npu/layer/weights-19"), Path("build/npu/layer/attention")
STATES = Path("build/npu/routes/states-19.bin")
STEP = 8  # The cache's positions must be a multiple of this.
NEVER = -1000.0  # Added to the score of a token that may not be seen.
KINDS = {
    "attn.down": "mix",
    "attn.up": "mix",
    "mlp.down": "mix",
    "mlp.up": "mix",
    "attention.in": "in",
    "attention.out": "out",
}
SHAPES = {
    "q_proj": (HEADS * WIDE * 2, 2048),
    "k_proj": (PAIR * WIDE, 2048),
    "v_proj": (PAIR * WIDE, 2048),
    "o_proj": (2048, HEADS * WIDE),
}
exact.SHAPES.update(SHAPES)


@functools.lru_cache(None)
def original(name):
    path = WEIGHTS / f"{name}.weight"
    shape = exact.SHAPES.get(name.split(".")[-1], (-1,))
    return exact.bf16(path.read_bytes()).reshape(shape).astype(np.float64)


def arranged():
    """Queries, keys, values and gates as rows of one matrix, in the order of layer.cpp."""
    q = original("self_attn.q_proj").reshape(HEADS, 2, WIDE, 2048)
    k, v = (
        original(f"self_attn.{n}_proj").reshape(PAIR, WIDE, 2048) for n in ("k", "v")
    )
    groups = [np.concatenate([q[EACH * h : EACH * (h + 1), 0], k[h : h + 1]]) for h in range(PAIR)]  # fmt: skip
    return np.concatenate([*groups, v, q[:, 1]]).reshape(-1, 2048)


def whole(name):
    if name == "attention.in":
        return arranged()
    if name == "attention.out":
        return original("self_attn.o_proj")
    return original(trial.PACKED[name])


@functools.lru_cache(None)
def packed(name):
    path = FOLDER / f"{name}.npz"
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        q, s, count = compact.small(whole(name).astype(np.float32), KINDS[name])
        np.savez(path, q=q, s=(s / trial.UNIT).astype(np.float16), count=count)
    with np.load(path) as f:
        return f["q"], f["s"]


@functools.lru_cache(None)
def matrix(name, ours):
    if not ours:
        return whole(name)
    q, s = packed(name)
    return q * s.astype(np.float64) * trial.UNIT


def weight(name, ours=True):
    """A small weight by its original name, as the NPU holds it or as it was."""
    w = original(name)
    return w.astype(np.float16).astype(np.float64) if ours else w


@functools.lru_cache(None)
def bias(name):
    """What the rounding of a matrix adds on average, as the NPU holds it.

    Most of the input of attention.out is the same for every token, so its rounding error is too. The mean input comes
    from another text than the tests.
    """
    with np.load(FOLDER / "means.npz") as f:
        error = (matrix(name, False) - matrix(name, True)) @ f[name]
    s = packed(name)[1].reshape(-1).astype(np.float64)
    return (error / s).astype(np.float16) * s


def product(name, x, ours, seen=None):
    if seen is not None:
        seen[name] = x.mean(0)
    return x @ matrix(name, ours).T + (bias(name) if ours else 0)


def rotate(x):
    """Turn the first 64 channels by the token's position. x is [token, ..., channel]."""
    angle = np.arange(len(x))[:, None] * THETA ** (-np.arange(0, TURNED, 2) / TURNED)
    c, s = (f(angle).reshape(len(x), *[1] * (x.ndim - 2), -1) for f in (np.cos, np.sin))
    a, b = x[..., :32], x[..., 32:64]
    return np.concatenate([a * c - b * s, a * s + b * c, x[..., 64:]], -1)


def factors(first, tokens):
    """What the CPU gives the NPU to do the same: factors for a vector and for its partner 32 channels away."""
    angle = (first + np.arange(tokens))[:, None] * THETA ** (-np.arange(0, 64, 2) / 64)
    c, s = np.ones((tokens, WIDE)), np.zeros((tokens, WIDE))
    c[:, :64], s[:, :64] = np.tile(np.cos(angle), 2), np.tile(np.sin(angle), 2)
    return c, s


def mix(r, block, ours, seen):
    """layer.mix for many tokens. The graph takes the quarter of the mean over the streams into its input."""
    w = lambda n: weight(f"{block}_hyper_connection.{n}", ours)
    x = exact.rms(r, 1 + w("hc_norm")).reshape(len(r), -1)
    low = exact.silu(product(f"{block}.down", x / 4, ours, seen))
    gate = exact.sigmoid(product(f"{block}.up", low, ours, seen))
    share = 2 * exact.sigmoid(x / 4 @ w("block_inject_weight").T)
    return (x * gate).reshape(r.shape).mean(1), share


def attend(x, ours=True, seen=None, steps=None):
    count = len(x)
    flat = product("attention.in", x, ours, seen)
    qk = flat[:, : ROWS * WIDE].reshape(count, PAIR, EACH + 1, WIDE)
    q, k = (
        rotate(exact.rms(part, 1 + weight(f"self_attn.{n}_norm", ours)))
        for part, n in ((qk[:, :, :EACH], "q"), (qk[:, :, EACH], "k"))
    )
    v = flat[:, ROWS * WIDE : (ROWS + PAIR) * WIDE].reshape(count, PAIR, WIDE)
    score = np.einsum("thec,uhc->hetu", q, k, optimize=True) / np.sqrt(WIDE)
    score[..., np.triu(np.ones((count, count), bool), 1)] = -np.inf
    share = np.exp(score - score.max(-1, keepdims=True))
    share /= share.sum(-1, keepdims=True)
    read = np.einsum("hetu,uhc->thec", share, v, optimize=True).reshape(count, -1)
    gate = exact.sigmoid(flat[:, (ROWS + PAIR) * WIDE :])
    if steps is not None:
        steps.update(score=score, share=share, heads=read, open=read * gate)
    return product("attention.out", read * gate, ours, seen), k, v


def recorded(name=""):
    """The residual before and after the layer, [token, before or after, stream, channel]."""
    size = 16 + 4 * 8192
    path = STATES.with_name(f"{STATES.stem}{name}.bin")
    raw = np.fromfile(path, np.uint8).reshape(-1, 2, size)[:, :, 16:]
    return raw.copy().view("<f4").reshape(-1, 2, 4, 2048).astype(np.float64)


def front(given, ours=True, seen=None):
    """Everything before the experts for a text's residuals, [token, stream, channel], as {name: [token, ...]}."""
    x, share = mix(given, "attn", ours, seen)
    out, key, value = attend(x, ours, seen)
    r2 = given + share[:, :, None] * out[:, None]
    y, share2 = mix(r2, "mlp", ours, seen)
    score = y @ weight("mlp.gate", ours).T
    names = ("r", "x", "share", "out", "key", "value", "r2", "y", "share2", "score")
    return dict(zip(names, (given, x, share, out, key, value, r2, y, share2, score)))


def constants():
    FOLDER.mkdir(exist_ok=True)
    seen = {}
    front(recorded("-other")[8:, 0], False, seen)
    np.savez(FOLDER / "means.npz", **seen)

    def one(name):
        q, s = packed(name)
        q.tofile(FOLDER / f"{name}.q4")
        # The graph works with half of each stream's share.
        factor = 2 if name == "attention.out" else 1
        (s * factor).astype(np.float16).tofile(FOLDER / f"{name}.scale.f16")
        (bias(name) / s.reshape(-1)).astype(np.float16).tofile(
            FOLDER / f"{name}.bias.f16"
        )
        with np.load(FOLDER / f"{name}.npz") as f:
            bits = compact.huffman.cost(f["count"], 8)
        return f"{name:14} {q.size / 1e6:5.1f}M weights, {bits:.2f} bits"

    def half(name, a):
        np.asarray(a).astype(np.float16).tofile(FOLDER / f"{name}.f16")

    with ThreadPoolExecutor(3) as pool:
        print("\n".join(pool.map(one, KINDS)))
    for short in ("attn", "mlp"):
        long = f"{short}_hyper_connection"
        half(f"{short}.gain", (1 + original(f"{long}.hc_norm")) * np.sqrt(2048) / 4)
        half(f"{short}.inject", original(f"{long}.block_inject_weight"))
    half("router", original("mlp.gate"))
    # Queries also take the 1 / 16 of the scores and the root mean square of both: 16 * 16 / 16.
    q, k = (1 + original(f"self_attn.{n}_norm") for n in ("q", "k"))
    half(
        "attention.gain", np.tile(np.vstack([np.tile(16 * q, (EACH, 1)), k]), (PAIR, 1))
    )
    # The first half of turn:N comes from layer 20.
    for f in (compact.FOLDER / "step12.3").iterdir():
        if f.name.startswith(("shared", "slot")):
            (FOLDER / f.name).write_bytes(f.read_bytes())


def quality():
    """The last eight tokens: this reference against the engine, and our weights against the original ones."""
    exact.WEIGHTS = WEIGHTS
    plain, checks = lambda n: weight(n, False), []
    given, engine = recorded()[:, 0], recorded()[:, 1]
    true, ours = front(given, False), front(given)
    with mock.patch(f"{__name__}.bias", lambda name: 0):
        no_bias = front(given)
    for t in range(-8, 0):
        moe = exact.experts(true["y"][t], w=plain)[0]
        change = true["r2"][t] + true["share2"][t][:, None] * moe - true["r"][t]
        theirs = engine[t] - true["r"][t]
        block, uncorrected, corrected = (
            a["r2"][t] - a["r"][t] for a in (true, no_bias, ours)
        )
        size = np.linalg.norm(change)
        checks.append(
            [
                (change * theirs).sum() / size / np.linalg.norm(theirs),
                np.linalg.norm(change - theirs) / size,
                np.linalg.norm(block) / size,
                exact.compare(uncorrected, block),
                exact.compare(corrected, block),
            ]
        )
    cosine, engine, part, before, after = np.mean(checks, 0)
    print(
        f"the engine's 2-bit layer against this reference: cosine {cosine:.3f}, error {engine:.3f}"
    )
    print(
        f"attention is {part:.2f} of the layer's change. Its error below 4 bits is {before:.3f}, or {after:.3f} with the bias"
    )


def plan(part, tokens, context):
    """Write the inputs and the plan of a part. Return the expected outputs as {file: (name, array)}."""
    tag, here = f"{trial.tagged(part, tokens)}.{context}", trial.WORK / "in"
    lines, want = [], {}

    def put(name, a, file=None):
        path = here / f"{file or tag}.{name}"
        np.asarray(a).astype(np.float16).tofile(path)
        lines.append(f"in {path.name} 0 {path.stat().st_size}")

    def get(name, a):
        lines.append(f"out {tag}.{name} 0 {2 * a.size}")
        want[f"{tag}.{name}"] = (name, a)

    before = recorded()[:-8, 0]
    given = recorded()[-8:, 0][:tokens]
    if part.startswith("turn"):
        # Start with the experts of layer 20 on its own recorded inputs, as step:N does.
        trial.switch(compact.FOLDER)
        rows = trial.reference(tokens)
        trial.plan(part.replace("turn", "step"), tokens)
        old = (
            here / f"{trial.tagged(part, tokens).replace('turn', 'step')}.plan"
        ).read_text()
        lines += [
            ln
            for ln in old.splitlines()
            if ln.startswith("in ")
            and not ln.split()[1].endswith((".state", ".before"))
        ]
        given = np.stack([r["end"] for r in rows])
    after, first = front(np.concatenate([before, given])), len(before)
    if first > context:
        raise ValueError(f"The recording holds {first} tokens")
    # The network keeps keys at unit length. The queries carry the factor.
    after["key"] = after["key"] / 16
    now = {n: a[first:] for n, a in after.items()}
    if part in ("attention", "steps"):
        put("x", now["x"])
    elif part == "full":
        put("r", now["r"])
    elif part == "looks":
        put("r", now["r"])
        put("x", now["x"])
        put("share", now["share"] / 2)
    for name, a in zip(("cosine", "sine"), factors(first, tokens)):
        put(name, a)
    if part == "looks":  # Each token has a mask of its own, also for the tokens of the pass.
        old = np.broadcast_to(np.where(np.arange(context) < first, 0, NEVER), (tokens, context))
        new = np.where(np.arange(-(-tokens // STEP) * STEP) <= np.arange(tokens)[:, None], 0, NEVER)
        put("mask", np.concatenate([old, new], 1))
    else:
        put("empty", np.where(np.arange(context) < first, 0, NEVER))
    for name in ("key", "value"):
        for h in range(PAIR):
            put(f"{name}s{h}", np.pad(after[name][:first, h], ((0, context - first), (0, 0))))
    if part in ("attention", "steps"):
        get("out", 2 * now["out"])
    else:
        get("score", now["score"])
        get("next_r2", now["r2"].reshape(tokens, -1))
        get("next_y", now["y"])
        get("next_share2", now["share2"] / 2)
    for name in ("key", "value"):
        for h in range(PAIR):
            get(f"{name}{h}", now[name][:, h])
    if part == "steps":
        inner = {}
        attend(after["x"], steps=inner)
        # [head pair, token * query, old and then new positions]
        for name in ("score", "share"):
            a = inner[name][:, :, first:].transpose(0, 2, 1, 3)
            gap = NEVER if name == "score" else 0
            old = np.pad(
                a[..., :first],
                [(0, 0)] * 3 + [(0, context - first)],
                constant_values=gap,
            )
            get(name, np.maximum(np.concatenate([old, a[..., first:]], -1), NEVER))
        get(
            "heads", inner["heads"][first:].reshape(tokens, PAIR, -1).transpose(1, 0, 2)
        )
        get("open", inner["open"][first:])
    lines.sort(key=lambda s: s.startswith("out"))
    (here / f"{tag}.plan").write_text("\n".join(lines) + "\n")
    return tag, want


def network(part, tokens, context, options=f"{compact.SMALL} {compact.CORES}"):
    if context % STEP:  # The graph pads the new tokens itself.
        raise ValueError(f"{context} positions: the NPU reads rows wrongly unless they are a multiple of {STEP} wide")
    net = compact.network(
        part, tokens, str(context), options, FOLDER, CONTEXT=str(context)
    )
    return net


def run(jobs, rounds=100):
    """Time each part and check it. All networks are compiled at the same time first."""
    trial.OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool, ProcessPoolExecutor(3) as makers:
        plans = [makers.submit(plan, *job) for job in jobs]
        nets = list(pool.map(lambda j: network(*j), jobs))
        plans = [p.result() for p in plans]  # Finish before anything is timed.
    for net, (tag, want) in zip(nets, plans):
        lines = (trial.WORK / "in" / f"{tag}.plan").read_text().splitlines()
        names = {ln.split()[1] for ln in lines if ln.startswith("in ")}
        files = [
            compact.FOLDER / n if n == "table.bin" else trial.WORK / "in" / n
            for n in names
        ]
        trial.visit(
            [
                Path("build/npu/push/layer"),
                net,
                trial.WORK / "in" / f"{tag}.plan",
                *files,
            ],
            [f"run {net.name} {tag}.plan {rounds}"],
            [f"{f}.out" for f in want],
            trial.OUT,
        )
        print(
            "   error against exact arithmetic:",
            trial.score(want, trial.OUT),
            flush=True,
        )


if __name__ == "__main__":
    mode, *jobs = sys.argv[1:] or ["help"]
    if mode == "fetch":
        exact.WEIGHTS = WEIGHTS
        exact.download(LAYER)
    elif mode in ("constants", "quality"):
        globals()[mode]()
    elif mode in ("run", "make"):
        jobs = [(p, int(n), int(c)) for p, n, c in (j.split(",") for j in jobs)]
        if mode == "run":
            run(jobs)
        else:
            with ThreadPoolExecutor(4) as pool:
                for net in pool.map(lambda j: network(*j), jobs):
                    print(net, net.stat().st_size)
    else:
        raise SystemExit(__doc__)
