"""Run one real Qwen4 layer on the NPU and compare it with exact arithmetic.

usage: python npu/layer_trial.py constants
       python npu/layer_trial.py run [PART,TOKENS]...
       python npu/layer_trial.py cpu
       python npu/layer_trial.py clean

`constants` writes the weights, once. `run` compiles each part on the phone, repairs run-time INT4 weights here,
runs every network twice in opposite order and checks the results. Parts are listed in layer.cpp. `cpu` times the
CPU's update of the DeltaNet states with the results of recur,3. `clean` removes the folder from the phone, which
`run` leaves there so that large files travel once.

The inputs are eight tokens in a row that capture.py recorded at layer 20. Weights are the original ones,
in INT4 with a scale per row, except small matrices in FP16. The reference uses the same INT4 weights in
float64, so the error shown is the NPU's alone. The effect of INT4 itself is shown separately.
"""

import functools
import hashlib
import sys
from pathlib import Path

import layer as exact
import numpy as np
import phone
from original import quantise
from pack import pack4
from rebind import rebind

WORK = Path("build/npu/layer")
DATA, NETS, OUT = WORK / "constants", WORK / "net", WORK / "out"
UNIT, BANK, CHOSEN, TILE = 1 / 64, 48, 6, 512 << 10
PACKED = {
    "attn.down": "attn_hyper_connection.input_mix_weight_down",
    "attn.up": "attn_hyper_connection.input_mix_weight_up",
    "mlp.down": "mlp_hyper_connection.input_mix_weight_down",
    "mlp.up": "mlp_hyper_connection.input_mix_weight_up",
    "delta.qkv": "linear_attn.in_proj_qkv",
    "delta.z": "linear_attn.in_proj_z",
    "delta.out": "linear_attn.out_proj",
    "shared.gate": "mlp.shared_expert.gate_proj",
    "shared.up": "mlp.shared_expert.up_proj",
    "shared.down": "mlp.shared_expert.down_proj",
}
NAMES = {v: k for k, v in PACKED.items()}


COMPACT = (
    None  # The folder with weights below 4 bits, when those are used. See compact.py.
)


def switch(folder):
    """Use the weights in `folder` from here on."""
    global COMPACT
    COMPACT = folder
    for cached in (packed, weight, expert4, routed, loaded, ours):
        cached.cache_clear()


@functools.lru_cache(None)
def packed(name):
    """INT4 values and FP16 row scales of a large matrix, computed once and kept on disk."""
    path = (COMPACT or WORK / "int4") / f"{name}.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        full = exact.weight(PACKED[name]).astype(np.float32)
        if name == "delta.out":  # The gain of the norm before it goes in here too.
            full = full * np.tile(exact.weight("linear_attn.norm"), 32).astype(
                np.float32
            )
        parts = [quantise(full[i : i + 512]) for i in range(0, len(full), 512)]
        np.savez(
            path,
            q=np.concatenate([p[0] for p in parts]),
            s=np.concatenate([p[1] for p in parts]),
        )
    with np.load(path) as f:
        return f["q"], f["s"] if COMPACT else (f["s"] / UNIT).astype(np.float16)


@functools.lru_cache(None)
def weight(name):
    """What the NPU holds, in float64."""
    if name in NAMES:
        q, scale = packed(NAMES[name])
        w = q * scale.astype(np.float64) * UNIT
        return (
            w / np.tile(exact.weight("linear_attn.norm"), 32)
            if name.endswith("out_proj")
            else w
        )
    return exact.weight(name).astype(np.float16).astype(np.float64)


@functools.lru_cache(None)
def expert4(index):
    if COMPACT:
        path = COMPACT / f"expert.{index}.npz"
        if not path.exists():
            import compact

            compact.expert(index)
        with np.load(path) as f:
            return [(f[f"q{j}"], f[f"s{j}"] * np.float32(UNIT)) for j in range(3)]
    return [quantise(w.astype(np.float32)) for w in exact.expert(index)]


@functools.lru_cache(None)
def routed(index):
    return [
        q * (s / UNIT).astype(np.float16).astype(np.float64) * UNIT
        for q, s in expert4(index)
    ]


@functools.lru_cache(None)
def inputs():
    """Recorded inputs of the eight tokens, rounded to FP16 as the NPU gets them."""
    return [
        tuple(p.astype(np.float16).astype(np.float64) for p in before)
        for before, _ in exact.recorded()
    ]


@functools.lru_cache(None)
def loaded():
    """The 48 experts in the bank: every one these tokens pick, then others in order."""
    if COMPACT:
        return np.load(COMPACT / "loaded.npy").tolist()
    wanted = []
    for residual, state, history in inputs():
        wanted += exact.layer(residual, state, history, w=weight, routed=routed)[
            3
        ].tolist()
    wanted = list(dict.fromkeys(wanted + list(range(256))))[:BANK]
    return wanted


def half(path, a):
    np.asarray(a).astype(np.float16).tofile(DATA / path)


def folded(name):
    """Weights as the program holds them. Constant factors of the layer are folded in."""
    q, scale = packed(name)
    factor = {"delta.out": 2 * np.sqrt(exact.DIM), "shared.down": 2}.get(name, 1)
    return q, (scale * factor).astype(np.float16)


def constants():
    DATA.mkdir(parents=True, exist_ok=True)
    w = exact.weight
    for name in PACKED:
        q, scale = folded(name)
        q.tofile(DATA / f"{name}.q4")
        scale.tofile(DATA / f"{name}.scale.f16")
    # Stand-in for a slice of the vocabulary matrix: the largest projection, four times over.
    q, scale = packed("delta.qkv")
    np.tile(q, (4, 1)).tofile(DATA / "head.q4")
    np.tile(scale, (4, 1)).tofile(DATA / "head.scale.f16")
    for short, long in (
        ("attn", "attn_hyper_connection"),
        ("mlp", "mlp_hyper_connection"),
    ):
        half(f"{short}.gain.f16", (1 + w(f"{long}.hc_norm")) * np.sqrt(2048) / 4)
        half(f"{short}.inject.f16", w(f"{long}.block_inject_weight"))
    half("delta.kernel.f16", w("linear_attn.conv1d").T)
    half("delta.a.f16", w("linear_attn.in_proj_a") / 2)
    half("delta.b.f16", w("linear_attn.in_proj_b"))
    half("delta.offset.f16", w("linear_attn.dt_bias") / 2)
    half("delta.rate.f16", np.exp(w("linear_attn.A_log")))
    half("shared.open.f16", w("mlp.shared_expert_gate"))
    # Rows of loaded experts come first, so a choice below 48 is already the expert's place in the bank.
    order = loaded() + [e for e in range(256) if e not in loaded()]
    half("router.f16", w("mlp.gate")[order])
    bank, table = [], []
    for e in loaded():
        parts = expert4(e)
        bank += [pack4(q) for q, _ in parts]
        table += [
            (s / UNIT * f).astype(np.float16).reshape(-1)
            for (_, s), f in zip(parts, (1, 1, 2))
        ]
    (WORK / "bank.bin").write_bytes(b"".join(map(bytes, bank)))
    np.concatenate(table).tofile(WORK / "table.bin")


def reference(tokens, w=weight, routed=routed, start=None):
    """Every intermediate value for the first `tokens` recorded tokens, or for the residuals in `start`."""
    if start is None and w is weight:
        return ours(tokens)
    return trace(
        [i[0] for i in inputs()[:tokens]] if start is None else start, w, routed
    )


@functools.lru_cache(None)
def ours(tokens):
    return trace([i[0] for i in inputs()[:tokens]], weight, routed)


def trace(given, w, routed, allowed=None):
    rows = []
    _, state, history = inputs()[0]
    for residual in given:
        x, share = exact.mix(residual, "attn_hyper_connection", w)
        flat = w("linear_attn.in_proj_qkv") @ x
        inner = {}
        normal, state, history = exact.recur(x, flat, state, history, w, inner)
        out = w("linear_attn.out_proj") @ (
            normal * exact.sigmoid(w("linear_attn.in_proj_z") @ x)
        )
        middle = residual + share[:, None] * out
        y, share2 = exact.mix(middle, "mlp_hyper_connection", w)
        moe, pick, score = exact.experts(y, w=w, routed=routed, allowed=allowed)
        rows.append(
            {
                "r": residual,
                "x": x,
                "share": share,
                "flat": flat,
                "normal": normal,
                "out": out,
                "r2": middle,
                "y": y,
                "share2": share2,
                "pick": pick,
                "score": score,
                "state": state,
                "history": history,
                "end": middle + share2[:, None] * moe,
                **inner,
            }
        )
    return rows


def stack(rows, key):
    return np.stack([r[key].reshape(-1) for r in rows])


def tagged(part, tokens):
    return f"{part.replace(':', '')}.{tokens}"


def plan(part, tokens):
    """Write the input files and the plan. Return the expected outputs as {file: array}."""
    rows, here = reference(tokens), WORK / "in"
    here.mkdir(exist_ok=True)
    lines, want = [], {}
    tag = tagged(part, tokens)

    def put(name, a, same=None):
        path = here / f"{tag}.{name}"
        np.asarray(a).astype(np.float16).tofile(path)
        lines.append(f"in {path.name} 0 {path.stat().st_size}")

    def get(name, a, size=None):
        a = np.asarray(a)
        lines.append(f"out {tag}.{name} 0 {size or 2 * a.size}")
        want[f"{tag}.{name}"] = (name, a)

    def put_state(n=""):
        put(f"state{n}", state)

    def get_state(rows, n=""):
        """What the CPU needs to update the state. All are [value head, token, ...]. The network returns updates before
        they are corrected for each other, and `back` to do that with."""
        for name in ("update", "key", "rate"):
            get(f"{name}{n}", np.stack([r[name] for r in rows], 1))
        if len(rows) > 1:
            get(f"back{n}", np.zeros((32, len(rows), len(rows))))
        want[f"{tag}.state{n}"] = (f"state{n}", (state, rows[-1]["state"]))

    _, state, history = inputs()[0]
    history = history.T
    order = loaded() + [
        e for e in range(256) if e not in loaded()
    ]  # Rows of the router, as constants() wrote them.
    if part == "mix":
        put("r", stack(rows, "r"))
        put("block", 2 * stack(rows, "out"))
        get("x", stack(rows, "x"))
        get("r2", stack(rows, "r2"))
    elif part == "project":
        x = stack(rows, "x").astype(np.float16).astype(np.float64)
        put("x", x)
        get("qkv", x @ weight("linear_attn.in_proj_qkv").T)
        get("z", x @ weight("linear_attn.in_proj_z").T)
    elif part == "head":
        put("x", stack(rows, "x"))
        get("scores", np.tile(stack(rows, "flat"), (1, 4)))
    elif part == "recur":
        put("x", stack(rows, "x"))
        put_state()
        put("before", history)
        put("flat", stack(rows, "flat"))
        get(
            "normal",
            stack(rows, "normal")
            / np.tile(exact.weight("linear_attn.norm"), 32)
            / np.sqrt(exact.DIM),
        )
        get("history", stack(rows, "flat"))
        get_state(rows)
    elif part == "delta":
        put("x", stack(rows, "x"))
        put_state()
        put("before", history)
        get("out", 2 * stack(rows, "out"))
        get("history", stack(rows, "flat"))
        get_state(rows)
    elif part == "front":
        put("r", stack(rows, "r"))
        put_state()
        put("before", history)
        get("score", stack(rows, "score")[:, order])
        get("r2", stack(rows, "r2"))
        get("y", stack(rows, "y"))
        get("share2", stack(rows, "share2") / 2)
        get("history", stack(rows, "flat"))
        get_state(rows)
    elif part.startswith("whole"):
        # Every layer uses the weights of layer 20 again and starts from the recorded state.
        layers = [rows]
        for _ in range(1, int(part.partition(":")[2] or 1)):
            layers.append(
                trace([r["end"] for r in layers[-1]], weight, routed, loaded())
            )
        put("r", stack(rows, "r"))
        get("end", stack(layers[-1], "end"))
        for n, rows in enumerate(layers):
            put_state(n)
            put(f"before{n}", history)
            if n == 0:
                lines.append(f"in bank.bin 0 {BANK * 3 * TILE}")
                lines.append(f"in table.bin 0 {BANK * 3072 * 2}")
                for i in range(CHOSEN * tokens * 3):
                    lines.append(f"in copy {i * TILE} {2 * TILE}")
            get(f"score{n}", stack(rows, "score")[:, order])
            get(f"history{n}", stack(rows, "flat"))
            get_state(rows, n)
            get(
                f"pick{n}",
                [[loaded().index(e) for e in r["pick"]] for r in rows],
                4 * CHOSEN * tokens,
            )
            lines.append(f"out copy 0 {CHOSEN * tokens * 3 * TILE}")
    else:
        # A step ends with the front of the next layer. It uses the same weights again, with the state reset.
        n = int(part.split(":")[1])
        distinct = list(dict.fromkeys(e for r in rows for e in r["pick"].tolist()))
        use = (distinct + [e for e in loaded() if e not in distinct])[:n]
        if len(distinct) > n:
            raise ValueError(f"{tokens} tokens pick {len(distinct)} experts")
        put("r2", stack(rows, "r2"))
        put("y", stack(rows, "y"))
        put("share2", stack(rows, "share2") / 2)
        given = np.zeros((tokens, n))
        for t, r in enumerate(rows):
            s = np.exp(r["score"][r["pick"]] - r["score"].max())
            given[t, [use.index(e) for e in r["pick"]]] = s / s.sum()
        for k in range(n):
            put(f"given{k}", given[:, k])
        for e in use:
            at = loaded().index(e) * 3072 * 2
            lines += [
                f"in table.bin {at} 1024",
                f"in table.bin {at + 1024} 1024",
                f"in table.bin {at + 2048} 4096",
            ]
        for e in (
            use if not COMPACT else ()
        ):  # Compact weights are constants, not inputs.
            for j in range(3):
                lines.append(
                    f"in bank.bin {(3 * loaded().index(e) + j) * TILE} {2 * TILE}"
                )
        if part.startswith("experts"):
            get("end", stack(rows, "end"))
        else:
            after = reference(tokens, start=np.stack([r["end"] for r in rows]))
            put_state()
            put("before", history)
            get("score", stack(after, "score")[:, order])
            get("next_r2", stack(after, "r2"))
            get("next_y", stack(after, "y"))
            get("next_share2", stack(after, "share2") / 2)
            get("history", stack(after, "flat"))
            get_state(after)
    # Inputs first, then outputs, each in the network's order.
    lines.sort(key=lambda s: s.startswith("out"))
    (here / f"{tag}.plan").write_text("\n".join(lines) + "\n")
    return want


def score(want, folder):
    """Compare saved outputs with the exact ones, as a line of text."""

    def read(file, shape, kind="<f2"):
        # The hardware pads short rows, so there can be more values than asked for.
        raw = np.fromfile(folder / f"{file}.out", kind)
        return (
            raw.reshape(int(np.prod(shape[:-1])), -1)[:, : shape[-1]]
            .reshape(shape)
            .astype(np.float64)
        )

    text = []
    for file, (name, a) in want.items():
        if name.startswith("state"):
            # Update the state as the CPU would, from what the NPU returned. Compare the change, not the state.
            before, after = a
            part = lambda n, file=file: read(
                file.replace(".state", f".{n}"),
                want[file.replace(".state", f".{n}")][1].shape,
            )
            u, k, rate = (part(n) for n in ("update", "key", "rate"))
            back = part("back") if u.shape[1] > 1 else None
            for t in range(1, u.shape[1]):
                u[:, t] -= np.einsum("hs,hsj->hj", back[:, t, :t], u[:, :t])
            true = want[file.replace(".state", ".update")][1]
            text.append(f"update {exact.compare(u, true):.2g}")
            state = before
            for t in range(rate.shape[1]):
                state = exact.advance(state, u[:, t], k[:, t], rate[:, t])
            text.append(
                f"{name} change {exact.compare(state - before, after - before):.2g}"
            )
        elif name.startswith(("update", "back")):
            pass  # Checked with the state.
        elif name.startswith("pick"):
            good = [set(g) == set(b) for g, b in zip(read(file, np.shape(a), "<i4"), a)]
            text.append(f"{name} {sum(good)}/{len(good)}")
        else:
            text.append(f"{name} {exact.compare(read(file, a.shape), a):.2g}")
    return ", ".join(text)


def visit(files, commands, fetch=(), folder=None, limit=110, program="layer"):
    """Send what changed, run each command on an idle phone and fetch results."""
    here = f"{phone.REMOTE}/t"
    phone.library()
    _, listing = phone.shell(f"cd {here} && md5sum * 2>/dev/null")
    there = {
        name: digest
        for digest, name in (
            ln.split(None, 1) for ln in listing.splitlines() if "  " in ln
        )
    }
    for f in files:
        if there.get(f.name) != hashlib.md5(f.read_bytes()).hexdigest():
            phone.wait_idle()
            phone.adb("push", str(f), here + "/", timeout=300)
    phone.shell(f"chmod 700 {here}/{program}")
    for command in commands:
        phone.wait_idle()
        code, log = phone.shell(
            f"cd {here} && LD_LIBRARY_PATH=../lib timeout {limit} ./{program} {command}",
            timeout=limit + 30,
        )
        print(
            "\n".join(ln for ln in log.splitlines() if not ln.startswith("note:")),
            flush=True,
        )
        if code:
            raise RuntimeError(f"{program} {command} ended with code {code}")
    for name in fetch:
        phone.wait_idle()
        phone.adb("pull", f"{here}/{name}", str(folder))


def run(jobs, rounds=100):
    for folder in (NETS, OUT):
        folder.mkdir(parents=True, exist_ok=True)
    program = Path("build/npu/push/layer")
    # A constant network of the same graph repairs run-time weights. Four layers have every program a chain needs.
    donors = {}
    for part, tokens in jobs:
        if part.startswith(("whole", "step", "experts")):
            deep = int(part.partition(":")[2] or 1)
            donors[part, tokens] = (
                f"whole:{min(deep, 4)}" if part.startswith("whole") else part
            )
    build = [f"make {p} {n} . {tagged(p, n)}.raw" for p, n in jobs]
    build += [
        f"fixed {p} {n} . {tagged(p, n)}.fixed"
        for p, n in sorted({(d, n) for (_, n), d in donors.items()})
    ]
    visit(
        [program, *sorted(DATA.iterdir())], build, [b.split()[-1] for b in build], NETS
    )
    files, commands, fetch, wanted = [program], [], [], {}
    for part, tokens in jobs:
        tag = tagged(part, tokens)
        net = (NETS / f"{tag}.raw").read_bytes()
        if (part, tokens) in donors:
            net = rebind(
                net,
                (NETS / f"{tagged(donors[part, tokens], tokens)}.fixed").read_bytes(),
            )
        (NETS / tag).write_bytes(net)
        wanted[tag] = plan(part, tokens)
        lines = (WORK / "in" / f"{tag}.plan").read_text().splitlines()
        own = {ln.split()[1] for ln in lines if ln.startswith(f"in {tag}")}
        shared = (
            {ln.split()[1] for ln in lines if ln.startswith("in ")} - own - {"copy"}
        )
        files += [
            NETS / tag,
            *(WORK / "in" / f for f in (*own, f"{tag}.plan")),
            *(WORK / f for f in shared),
        ]
        commands.append(f"run {tag} {tag}.plan {rounds}")
        fetch += [
            f"{f}.out"
            for f, (name, _) in wanted[tag].items()
            if not name.startswith("state")
        ]
    visit(list(dict.fromkeys(files)), commands + commands[::-1], fetch, OUT)
    for tag, want in wanted.items():
        print(f"{tag} error against exact arithmetic: {score(want, OUT)}")


def main(mode, *jobs):
    if mode == "constants":
        constants()
    elif mode == "run":
        split = [(part, int(tokens)) for part, tokens in (j.split(",") for j in jobs)]
        run(
            split
            or [
                ("front", 1),
                ("front", 3),
                ("step:6", 1),
                ("step:10", 2),
                ("step:12", 3),
                ("step:15", 4),
            ]
        )
    elif mode == "cpu":
        visit(
            [Path("build/npu/push/layer")],
            [f"commit 3 {n} 60 recur.3" for n in (1, 2, 3, 4)],
        )
    elif mode == "clean":
        phone.shell(f"rm -r {here}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:] or ["help"])
