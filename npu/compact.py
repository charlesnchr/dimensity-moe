"""A real Qwen4 layer with every large matrix below 4 bits, in the format of huffman.py.

usage: python npu/compact.py constants              write layer 20 in this format, 48 of its experts
       python npu/compact.py run PART,TOKENS...     time it with fixed experts, and with the same weights in INT8 and INT4
       python npu/compact.py choose PART,TOKENS...  new experts from the bank in every run
       python npu/compact.py quality LAYER...       what the format costs in accuracy, next to the CPU engine's 2 bits

PART is `step:N`, `experts:N` or another part of layer.cpp. Run npu/layer.py fetch, npu/capture.py states and
npu/host/build.sh first. Networks are compiled here, not on the phone.

Experts have no large outliers, so they are INT4 with a code for each value from -5 to 5. All experts of a layer share
one code table per matrix, so that a program can read any of them. The other matrices are INT8 with codes for -7 to 7
and an escape code for the rest: INT4 would clip weights of up to 56 times their row's rms.
"""

import functools
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import huffman
import layer as exact
import layer_trial as trial
import numpy as np
from mdla import LOAD, commands
from probe import code

FOLDER = Path("build/npu/layer/compact")
HOST = Path("build/npu/host")
SMALL = "--mdla3-wt-pruned"  # Store constant weights in this format. The compiler's name for it is misleading.
CORES = "--opt 3 --l1-size-kb 7168 --num-mdla 4"  # Without these, a program uses one matrix core.
# Step in units of the row's rms, and the worth of a bit. Experts are 2.1 bits, the output of DeltaNet 3.2.
RECIPE = {
    "expert": (1.05, 0.1),
    "shared": (0.75, 0.05),
    "mix": (0.65, 0),
    "in": (0.65, 0),
    "out": (0.45, 0.05),
}
KIND = {
    n: "out"
    if n == "delta.out"
    else {"delta": "in", "shared": "shared"}.get(n.split(".")[0], "mix")
    for n in trial.PACKED
}
CHECKS, FRONT = (
    16,
    65536,
)  # Rounds of random choices, and the bank's first bytes, which hold the experts' input.


def small(w, kind):
    """Integers, row scales and histogram of a matrix."""
    if kind == "expert":
        return huffman.fit(w, *RECIPE[kind])
    return huffman.fit(w, *RECIPE[kind], top=7, escape=8)


def dense(name):
    full = exact.weight(trial.PACKED[name]).astype(np.float32)
    if name == "delta.out":  # The gain of the norm before it goes in here too.
        full = full * np.tile(exact.weight("linear_attn.norm"), 32).astype(np.float32)
    q, s, count = small(full, KIND[name])
    np.savez(FOLDER / f"{name}.npz", q=q, s=(s / trial.UNIT).astype(np.float16))
    return name, q.size, huffman.cost(count, 8), count[-1] / q.size


def expert(index):
    """Write one expert. Returns its three histograms."""
    parts = [small(w, "expert") for w in exact.expert(index)]
    arrays = {f"q{j}": p[0] for j, p in enumerate(parts)}
    arrays |= {
        f"s{j}": (p[1] / trial.UNIT).astype(np.float16) for j, p in enumerate(parts)
    }
    np.savez(FOLDER / f"expert.{index}.npz", **arrays)
    return np.stack([p[2] for p in parts])


def books():
    """The code table of each of an expert's matrices."""
    return [huffman.book(c) for c in np.load(FOLDER / "count.npy")]


def encode(index):
    data, starts = b"", []
    for (q, _), book in zip(trial.expert4(index), books()):
        d, s = huffman.encode(q, *book)
        starts.append([len(data) + n for n in s])
        data += d
    return data, starts


def constants():
    FOLDER.mkdir(parents=True, exist_ok=True)
    use = trial.loaded()
    np.save(FOLDER / "loaded.npy", use)
    trial.switch(FOLDER)
    for f in trial.DATA.glob("*.f16"):
        if not f.name.endswith("scale.f16"):
            (FOLDER / f.name).write_bytes(f.read_bytes())
    with ProcessPoolExecutor(6) as pool:
        for name, size, bits, far in pool.map(dense, trial.PACKED):
            print(
                f"{name:12} {size / 1e6:5.1f}M weights, {bits:.2f} bits, {far:.2%} escaped"
            )
        np.save(FOLDER / "count.npy", sum(pool.map(expert, use)))
        done = list(pool.map(encode, use))
    for name in trial.PACKED:
        q, scale = trial.folded(name)
        q.tofile(FOLDER / f"{name}.q4")
        scale.tofile(FOLDER / f"{name}.scale.f16")
    # As in layer_trial.py, the largest projection four times over stands in for a slice of the vocabulary.
    q, scale = trial.packed("delta.qkv")
    np.tile(q, (4, 1)).tofile(FOLDER / "head.q4")
    np.tile(scale, (4, 1)).tofile(FOLDER / "head.scale.f16")
    at, starts = FRONT, []
    for data, own in done:
        starts.append([[at + n for n in part] for part in own])
        at += len(data)
    (FOLDER / "bank.weights").write_bytes(b"".join(d for d, _ in done))
    np.save(FOLDER / "starts.npy", starts)
    scales = [
        (s / trial.UNIT * f).astype(np.float16).reshape(-1)
        for e in use
        for (_, s), f in zip(trial.expert4(e), (1, 1, 2))
    ]
    np.concatenate(scales).tofile(FOLDER / "table.bin")
    each = (at - FRONT) / len(use)
    print(
        f"{len(use)} experts: {each / 2**20:.3f} MiB each, {each * 8 / 3 / 2**20:.2f} bits a weight in all"
    )


def slots(part, tokens):
    """Put a part's constants in a folder of their own, with the experts that the recorded tokens pick."""
    folder = FOLDER / trial.tagged(part, tokens)
    folder.mkdir(exist_ok=True)
    for f in [*FOLDER.glob("*.q4"), *FOLDER.glob("*.f16")]:
        (folder / f.name).unlink(missing_ok=True)
        os.link(f, folder / f.name)
    for k, e in enumerate(wanted(part, tokens)):
        for j in range(3):
            trial.expert4(e)[j][0].tofile(folder / f"slot.{3 * k + j}.q4")


def network(part, tokens, name, options, folder=None, **extra):
    """Compile a part whose constants `slots` has written, or lie in `folder`. `extra` goes to its environment."""
    tag = trial.tagged(part, tokens)
    folder = folder or FOLDER / tag
    sdk = next(
        Path(".venv/lib").glob("python3*/site-packages/ai_edge_litert_sdk_mediatek")
    )
    trial.NETS.mkdir(exist_ok=True)
    out, logs = trial.NETS / f"{tag}.{name}", HOST / f"{tag}.{name}"
    logs.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": f"{(HOST / 'libs').resolve()}:{(sdk / 'data/v9_0_3/host/lib').resolve()}",
        "MTKNN_ADAPTER_DLA_PLATFORM": "mt6993",
        "MTKNN_ADAPTER_DLA_DIR": str(logs.resolve()),
        "OPTIONS": options,
        **extra,
    }
    command = [HOST / "layer", "compact", part, str(tokens), folder, out]
    done = subprocess.run(
        command, check=False, env=env, capture_output=True, text=True, timeout=300
    )
    for f in logs.iterdir():
        f.unlink()
    if done.returncode or "compiled" not in done.stdout:
        raise RuntimeError(f"{tag}.{name}: {done.stdout[-300:]} {done.stderr[-300:]}")
    return out


def wanted(part, tokens):
    if ":" not in part:
        return []
    n = int(part.split(":")[1])
    picked = list(
        dict.fromkeys(e for r in trial.reference(tokens) for e in r["pick"].tolist())
    )
    return (picked + [e for e in trial.loaded() if e not in picked])[:n]


def given(tag):
    """The input files that a plan names."""
    lines = (trial.WORK / "in" / f"{tag}.plan").read_text().splitlines()
    names = {ln.split()[1] for ln in lines if ln.startswith("in ")}
    return [FOLDER / n if n == "table.bin" else trial.WORK / "in" / n for n in names]


VARIANTS = {
    "small": f"{SMALL} {CORES}",
    "onecore": SMALL,
    "plain": CORES,
    "plain1": "--relax-fp32",
}


def run(jobs, variants=VARIANTS, rounds=100):
    for job in jobs:
        slots(*job)
    with ThreadPoolExecutor(4) as pool:
        nets = list(
            pool.map(
                lambda a: network(*a[0], *a[1]),
                [(j, v) for j in jobs for v in variants.items()],
            )
        )
    program = Path("build/npu/push/layer")
    trial.OUT.mkdir(exist_ok=True)
    files, tags, want = [program, *nets], [], {}
    for part, tokens in jobs:
        tag = trial.tagged(part, tokens)
        want[tag] = trial.plan(part, tokens)
        files += [trial.WORK / "in" / f"{tag}.plan", *given(tag)]
        tags += [(tag, f"run {tag}.{v} {tag}.plan {rounds}") for v in variants]
    trial.visit(list(dict.fromkeys(files)), [], [], trial.OUT)
    for tag, command in tags:
        outs = [
            f"{f}.out"
            for f, (name, _) in want[tag].items()
            if not name.startswith("state")
        ]
        trial.visit([], [command], outs, trial.OUT)
        print(
            "   error against exact arithmetic:",
            trial.score(want[tag], trial.OUT),
            flush=True,
        )
    trial.visit([], [c for _, c in tags[::-1]])


def roles(blob, matrices):
    """Which of `matrices` a compressed LOAD reads, and its stream sizes: [(matrix, 8 sizes / 32)].

    Found by decoding the start of the streams, because the file does not say which load reads which weights.
    """
    raw = np.frombuffer(blob, np.uint8)
    n = len(raw) - 256
    ramp = np.ones(n, bool)
    for lane in range(16):
        ramp &= raw[16 * lane : 16 * lane + n] & 15 == lane
    begins = np.nonzero(ramp)[0]
    known = set(begins.tolist())
    heads = [m.reshape(-1)[huffman.order(*m.shape)[0, :12]] for m in matrices]
    found = []
    for _, words in code(blob):
        for _, op, p in commands(words):
            if op != LOAD or len(p) != 65:
                continue
            steps = [(p[i] - p[34]) * 32 for i in range(34, 42)]
            sizes = [(p[43 + i // 8] >> 4 * (i % 8) & 15) + 1 for i in range(16)]
            m = next(k for k in range(1, 17) if sum(2.0**-x for x in sizes[:k]) == 1)
            values = b"".join(int(v).to_bytes(4, "little") for v in p[45:49])[:m]
            book = {
                (s, c): (v & 15) - 16 * ((v & 15) > 7)
                for s, c, v in zip(sizes, huffman.canonical(sizes[:m]), values)
            }
            for at in begins:
                if all(int(at) + s in known for s in steps):
                    got = huffman.lanes(raw[at : at + 256], book, 12)
                    match = [(h == got).mean() for h in heads]
                    if max(match) > 0.9:
                        sizes = [p[i + 1] - p[i] for i in range(34, 42)]
                        found.append((int(np.argmax(match)), sizes))
                        break
    return found


def choose(part, tokens, rounds=150):
    """Swap random experts into the program before every run, and check what `experts:N` returns."""
    tag, n, use = trial.tagged(part, tokens), int(part.split(":")[1]), trial.loaded()
    slots(part, tokens)
    net = network(part, tokens, "choose", f"{SMALL} {CORES}")
    want, inputs = trial.plan(part, tokens), trial.WORK / "in"
    shapes = [(2048, 512) if k % 3 == 2 else (512, 2048) for k in range(3 * n)]
    first = [
        np.fromfile(FOLDER / tag / f"slot.{k}.q4", np.int8).reshape(s)
        for k, s in enumerate(shapes)
    ]
    role = roles(net.read_bytes(), first)
    if (
        sorted(r for r, _ in role) != list(range(3 * n))
        or len({tuple(s) for _, s in role}) < 3 * n
    ):
        raise ValueError("Cannot tell which load reads which expert")
    y = (inputs / f"{tag}.y").read_bytes()
    (FOLDER / "bank.bin").write_bytes(
        y.ljust(FRONT, b"\0") + (FOLDER / "bank.weights").read_bytes()
    )
    (FOLDER / "now.bin").write_bytes(bytes(n * 6144))
    lines, at = [], 0
    for ln in (inputs / f"{tag}.plan").read_text().splitlines():
        if ln.startswith(f"in {tag}.y "):
            ln = f"in bank.bin 0 {len(y)}"
        if ln.startswith(
            "in table.bin"
        ):  # The CPU copies the scales of the chosen experts here.
            size = int(ln.split()[3])
            ln, at = f"in now.bin {at} {size}", at + size
        lines.append(ln)
    (inputs / f"{tag}.swap").write_text("\n".join(lines) + "\n")
    pick = np.stack(
        [np.random.default_rng(i).permutation(len(use))[:n] for i in range(CHECKS)]
    )
    words = [
        len(use),
        n,
        CHECKS,
        len(role),
        *(w for r, sizes in role for w in (r, *sizes)),
    ]
    for book in books():
        words += huffman.table(*book)
    starts = np.load(FOLDER / "starts.npy") // 32
    np.concatenate(
        [np.array(w, "<u4").reshape(-1) for w in (words, starts, pick)]
    ).tofile(FOLDER / f"{tag}.choice")
    files = [
        Path("build/npu/push/layer"),
        net,
        inputs / f"{tag}.swap",
        FOLDER / f"{tag}.choice",
    ]
    files += [FOLDER / f for f in ("bank.bin", "now.bin", "table.bin")]
    files += [f for f in given(tag) if f.name not in ("table.bin", f"{tag}.y")]
    trial.OUT.mkdir(exist_ok=True)
    result = f"{tag}.{'end' if part.startswith('experts') else 'next_r2'}"
    assert result in want
    trial.visit(
        files,
        [f"swap {net.name} {tag}.swap {tag}.choice {rounds}"],
        [f"{result}.out"],
        trial.OUT,
    )
    got = np.fromfile(trial.OUT / f"{result}.out", "<f2").reshape(CHECKS, tokens, -1)
    worst = 0
    for i, chosen in enumerate(pick):
        end = expected(tag, tokens, [use[e] for e in chosen])
        if part.startswith(
            "step"
        ):  # A step goes on to the next layer, up to its router.
            after = trial.trace(
                [e.reshape(4, -1) for e in end], trial.weight, trial.routed, use
            )
            end = trial.stack(after, "r2")
        worst = max(worst, *(exact.compare(a, b) for a, b in zip(got[i], end)))
    print(
        f"   {CHECKS} random choices of {n} from {len(use)}, {tokens} tokens each: worst error {worst:.5f}"
    )


def expected(tag, tokens, experts):
    """The residual of each token after the shared expert and these routed ones."""
    run = lambda x, gate, up, down: down @ (exact.silu(gate @ x) * (up @ x))
    w, rows = trial.weight, []
    for t, r in enumerate(trial.reference(tokens)):
        x = r["y"]
        own = [w(f"mlp.shared_expert.{m}_proj") for m in ("gate", "up", "down")]
        total = exact.sigmoid(w("mlp.shared_expert_gate") @ x) * run(x, *own)
        for k, e in enumerate(experts):
            share = np.fromfile(trial.WORK / "in" / f"{tag}.given{k}", "<f2")[t]
            total = total + float(share) * run(x, *trial.routed(e))
        rows.append((r["r2"] + r["share2"][:, None] * total).reshape(-1))
    return rows


def quality(index):
    """The error in a layer's change of the residual, against the original weights, for eight recorded tokens."""
    if index != 20:
        exact.WEIGHTS = Path(f"build/npu/layer/weights-{index}")
        exact.download(index)
    kinds = {long: KIND[short] for short, long in trial.PACKED.items()}
    spent = []

    def ours(w, kind):
        q, s, count = small(w, kind)
        spent.append((w.size, huffman.cost(count, 0 if kind == "expert" else 8)))
        return (q * s).astype(np.float64)

    weight = functools.lru_cache(None)(
        lambda n: ours(exact.weight(n), kinds[n]) if n in kinds else exact.weight(n)
    )
    routed = functools.lru_cache(None)(
        lambda e: [ours(w, "expert") for w in exact.expert(e)]
    )
    error, engine = [], []
    for before, after in exact.recorded(index):
        start = [p.astype(np.float64) for p in before]
        true = exact.layer(*start)[0]
        change = np.linalg.norm(true - start[0])
        error.append(
            np.linalg.norm(exact.layer(*start, w=weight, routed=routed)[0] - true)
            / change
        )
        engine.append(np.linalg.norm(after[0] - true) / change)
    bits = sum(n * b for n, b in spent) / sum(n for n, _ in spent)
    return f"layer {index}: {bits:.2f} bits, error {np.mean(error):.3f}, the CPU engine's 2-bit weights {np.mean(engine):.3f}"


def main(mode, *jobs):
    if mode == "constants":
        return constants()
    if mode == "quality":
        with ProcessPoolExecutor(3) as pool:
            print("\n".join(pool.map(quality, map(int, jobs or (5, 20, 33)))))
        return
    trial.switch(FOLDER)
    jobs = [(part, int(tokens)) for part, tokens in (j.split(",") for j in jobs)]
    if mode == "run":
        run(jobs)
    elif mode == "choose":
        for job in jobs:
            choose(*job)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:] or ["help"])
