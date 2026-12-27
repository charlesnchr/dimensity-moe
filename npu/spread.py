"""Round the weights of the model so that the errors within a row cancel for inputs that the model really sees.

usage: python npu/spread.py run [LAYER...]   all layers, or from the first to the last of these
       python npu/spread.py experts           only the experts, in a third form of 1.5 bits
       python npu/spread.py finest            only the experts that chats use most, in the first form of 2.13 bits
       python npu/spread.py try LAYER...      bits against errors for the matrices of these layers, on texts that were left out

convert.py rounds each weight on its own. Here the error of a weight changes the weights after it in its row, so that the
result stays closer (GPTQ, arXiv 2210.17323). How inputs vary together comes from texts, so the gain holds for new texts only
as far as those are varied. build/npu/model/calib/texts.json has them as {name: token numbers}, and texts whose names begin
with `test.` are for `try`. The files are those of convert.py, in build/npu/model/spread, with the same code format.
"""

import ctypes
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import huffman
import numpy as np
import whole
from convert import ALIGN, EXPERTS, KIND
from whole import H

FOLDER, OUT = whole.FOLDER / "calib", whole.FOLDER / os.environ.get("SPREAD", "spread")
# As in compact.py, the first step in units of the row's rms and the worth of a bit.
RECIPE = {"expert": (1.3, 0.15), "shared": (0.95, 0.08), "mix": (1.05, 0.08), "in": (0.95, 0.06), "out": (0.75, 0.08)}
TINY = {"expert": (1.65, 0.25), "down": (1.5, 0.2)}  # For `experts`, those from this rank on by how often chats use them. 1.5 bits.
RARE = 128
FINEST, MOST_USED = (1.05, 0.1), 48  # For `finest`, those before this rank. chat.cpp takes no more of them. 2.13 bits.
DAMP, BLOCK, SAMPLE, GROUP = 0.3, 64, 3000, 2500  # GROUP is how many tokens go through a layer at once.


def factor(gram, damp=DAMP):
    """The upper triangle U with U' U = the inverse of the inputs' second moments, a little of the identity added."""
    h = gram.astype(np.float64)
    h[np.diag_indices(len(h))] += damp * np.diag(h).mean() + 1e-12
    return np.linalg.cholesky(np.linalg.inv(h)).T.astype(np.float32)


def spread(w, u, step, pull, top=5, escape=0):
    """Integers, row scales and histogram as from huffman.fit, whose scales are used. Column after column is rounded, and
    the columns that follow take over what the inputs let them make up for."""
    _, scale, count = huffman.fit(w, step, pull, top=top, escape=escape)
    size = huffman.lengths(count).astype(float)[: 2 * top + 1] if escape else huffman.lengths(count[:-1]).astype(float)
    values = np.arange(-top, top + 1)
    grid = np.arange(-256 * (top + 1), 256 * (top + 1) + 1) / 256
    best = ((grid[:, None] - values) ** 2 + pull * size).argmin(1).astype(np.int8) - np.int8(top)
    left, q = w.astype(np.float32) / scale, np.zeros(w.shape, np.int8)
    for a in range(0, w.shape[1], BLOCK):
        b = min(a + BLOCK, w.shape[1])
        errors = np.empty((len(w), b - a), np.float32)
        for j in range(a, b):
            v = left[:, j]
            q[:, j] = best[np.clip(np.rint(v * 256).astype(np.int32) + 256 * (top + 1), 0, len(best) - 1)]
            if escape and (far := np.abs(v) > top + 0.5).any():
                q[far, j] = np.clip(np.rint(v[far]), -127, 127)
            errors[:, j - a] = (v - q[:, j]) / u[j, j]
            left[:, j + 1 : b] -= np.outer(errors[:, j - a], u[j, j + 1 : b])
        left[:, b:] -= errors @ u[a:b, b:]
    inside = np.abs(q) <= top
    count = np.bincount(q[inside].astype(int) + top, minlength=2 * top + 1)
    return q, scale, np.append(count, q.size - inside.sum())


class Seen:
    """What a layer's large matrices got from all texts: the products of their inputs with each other and the means, for
    tokens that count, and the inputs themselves for the others."""

    def __init__(self):
        self.grams, self.means, self.rest, self.counts, self.inputs, self.picks, self.fit = {}, {}, {}, {}, [], [], []

    def add(self, short, x, fit):
        some = x[fit]
        if short not in self.grams:
            self.grams[short], self.means[short], self.rest[short], self.counts[short] = np.zeros((x.shape[1],) * 2, np.float32), 0, [], 0
        self.grams[short] += some.T @ some
        self.means[short], self.counts[short] = self.means[short] + some.sum(0), self.counts[short] + len(some)
        self.rest[short].append(x[~fit])

    def done(self):
        for short, count in self.counts.items():
            self.grams[short] /= count
            self.means[short], self.rest[short] = self.means[short] / count, np.concatenate(self.rest[short])
        for name in ("inputs", "picks", "fit"):
            setattr(self, name, np.concatenate(getattr(self, name) or [[]]))
        return self


class Catch(whole.Pass):
    """A run that notes what every large matrix gets, in `seen`. `fit` says which tokens count."""

    seen_by, only_experts = None, False

    def __init__(self, texts, fit):
        super().__init__(texts)
        self.fit = fit

    def product(self, w, short, x):
        if self.seen_by and not self.only_experts:  # These products take longer than the whole pass.
            self.seen_by.add(short, x, self.fit)
        return super().product(w, short, x)

    def experts(self, w, x):
        out = super().experts(w, x)
        if not self.seen_by:
            return out
        for name, a in (("inputs", x), ("picks", self.picks), ("fit", self.fit)):
            getattr(self.seen_by, name).append(a)
        return out


def expert(job):
    """One expert's integers, two to a byte, its scales and histograms. Without a recipe for the last matrix its weights are
    rounded one by one with the other recipe. At 2 bits that is as good, because its inputs are few and hardly alike."""
    layer, e, recipe, last = job
    here = FOLDER / f"now.{layer}"
    x, picks, gram = np.load(f"{here}.x.npy", "r"), np.load(f"{here}.picks.npy", "r"), np.load(f"{here}.gram.npy", "r")
    mine = np.flatnonzero((picks == e).any(1))
    rest = np.random.default_rng(e).permutation(len(x))[: max(SAMPLE - len(mine), SAMPLE // 3)]
    gate, up, down = whole.Original(layer).expert(e)
    # What all tokens have in common, and once more what those that want this expert have, if there are enough of them.
    own = x[mine].astype(np.float32)
    u = factor(gram + own.T @ own / max(len(own), 200))
    done = [spread(m, u, *recipe) for m in (gate, up)]
    if not last:
        return packed([*done, huffman.fit(down, *recipe, top=5, escape=0)])
    some = x[np.concatenate([mine[:SAMPLE], rest])].astype(np.float32)
    inner = whole.silu(some @ (done[0][0] * done[0][1]).T) * (some @ (done[1][0] * done[1][1]).T)
    own, other = inner[: min(len(mine), SAMPLE)], inner[min(len(mine), SAMPLE) :]
    gram = other.T @ other / len(other) + (2 * own.T @ own / len(own) if len(own) > 8 else 0)
    return packed([*done, spread(down, factor(gram), *last)])


def packed(done):
    pairs = []
    for q, _, _ in done:
        two = (q.reshape(-1) + 8).astype(np.uint8)
        pairs.append(two[::2] | two[1::2] << 4)
    return pairs, np.concatenate([s.reshape(-1) for _, s, _ in done]) / whole.UNIT, np.stack([c for _, _, c in done])


def write_experts(layer, folder, found):
    """The files of convert.py for a layer's experts."""
    books = [huffman.book(c) for c in sum(c for _, _, c in found)]
    starts, at = np.empty((EXPERTS, 27), np.uint32), 0
    with (folder / "experts.bits").open("wb") as bits, (folder / "experts.q4").open("wb") as packed:
        for e, (pairs, _, _) in enumerate(found):
            data = b""
            for j, two in enumerate(pairs):
                packed.write(two.tobytes())
                q = (np.stack([two & 15, two >> 4], 1).astype(np.int8) - np.int8(8)).reshape((H, 512) if j == 2 else (512, H))
                d, s = huffman.pack(q, *books[j])
                starts[e, 9 * j : 9 * j + 9] = (at + len(data) + np.array(s)) // 32
                data += d
            data += bytes(-len(data) % ALIGN)
            bits.write(data)
            at += len(data)
    np.stack([s for _, s, _ in found]).astype(np.float16).tofile(folder / "experts.scale.f16")
    starts.tofile(folder / "experts.start")
    np.array([huffman.table(*b) for b in books], np.uint32).tofile(folder / "experts.table")
    return at / EXPERTS / 2**20


def dense(run, w, short, folder):
    full, gram, mean = w.matrix(short).astype(np.float32), run.grams[short], run.means[short]
    q, s, count = spread(full, factor(gram), *RECIPE[KIND.get(short, "mix")], top=7, escape=8)
    held = (s / whole.UNIT).astype(np.float16)
    bias = full @ mean - (q @ mean) * held.reshape(-1).astype(np.float32) * np.float32(whole.UNIT)
    np.savez(folder / f"{short}.npz", q=q, s=held, bias=bias.astype(np.float32))
    return q.size, huffman.cost(count, 8) * q.size


def texts():
    return json.loads((FOLDER / "texts.json").read_text())


def forward(use, note=lambda layer: True):
    """What the texts `use` give in each layer that `note` names, with the usual weights. A few texts at a time go through the first part of a
    layer, because all of them would take many gigabytes. The experts get all at once, because unpacking them takes longest."""
    runs, group = [], []
    data = [(k, t) for k, t in texts().items() if use(k)]
    for k, t in data:
        group.append((k, t))
        if sum(len(u) for _, u in group) > GROUP or k == data[-1][0]:
            fit = np.concatenate([np.full(len(u), not n.startswith("test.")) for n, u in group])
            run = Catch([u for _, u in group], fit)
            runs.append([run, np.repeat(whole.embed_ours(np.concatenate(run.texts))[:, None], whole.STREAMS, 1)])
            group = []
    everything = Catch([t for _, t in data], np.concatenate([run.fit for run, _ in runs]))
    start = time.time()
    for layer in range(whole.LAYERS):
        w, Catch.seen_by = whole.Ours(layer), Seen() if note(layer) else None
        fronts = [run.front(w, r) for run, r in runs]
        out, at = everything.experts(w, np.concatenate([x for _, x, _ in fronts])), 0
        for pair in runs:
            r, x, share = fronts.pop(0)
            pair[1] = r + share[:, :, None] * out[at : at + len(x), None]
            at += len(x)
        print(f"layer {layer} read after {time.time() - start:.0f} s", file=sys.stderr, flush=True)
        del fronts, out
        yield layer, Catch.seen_by and Catch.seen_by.done(), runs
        if Catch.seen_by:
            Catch.seen_by.__dict__.clear()  # The caller may still hold it, and it is large.


def one_thread():
    """Several processes with several threads each would only get in each other's way."""
    for f in (Path(np.__path__[0]).parent / "numpy.libs").glob("*openblas*"):
        ctypes.CDLL(str(f)).scipy_openblas_set_num_threads64_(1)


def main(first=0, last=whole.LAYERS - 1, only=None):
    """`only` names a form of the experts, `experts` or `finest`. Else all matrices are rounded."""
    start = time.time()
    # The last matrix of an expert gains nothing from spread errors, so with few bits it gets more of them.
    recipes = {"experts": (TINY["expert"], TINY["down"]), "finest": (FINEST, None)}.get(only, (RECIPE["expert"],) * 2)
    ranks = {"experts": range(RARE, EXPERTS), "finest": range(MOST_USED)}.get(only, range(EXPERTS))
    Catch.only_experts = bool(only)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "4")), initializer=one_thread) as pool:
        list(pool.map(int, range(8)))  # Start the processes now, while there is little memory to share.
        missing = lambda layer: layer >= first and not (OUT / str(layer) / "note.json").exists()  # It may have been stopped.
        for layer, run, runs in forward(lambda k: not k.startswith("test."), missing):
            folder = OUT / str(layer)
            if not run:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            w = whole.Original(layer)
            sizes = np.sum([dense(run, w, short, folder) for short in whole.matrices(layer)], 0) if not only else (1, 0)
            here = FOLDER / f"now.{layer}"
            np.save(f"{here}.x.npy", run.inputs.astype(np.float16)), np.save(f"{here}.picks.npy", run.picks.astype(np.int16))
            np.save(f"{here}.gram.npy", run.inputs.T @ run.inputs / len(run.inputs))
            wanted = [e for e in range(EXPERTS) if not only or whole.ranks()[layer, e] in ranks]
            found = dict(zip(wanted, pool.map(expert, [(layer, e, *recipes) for e in wanted], chunksize=4)))
            none = [np.full(512 * H // 2, 0x88, np.uint8)] * 3, np.zeros(3072, np.float32), 0  # Zeros for those that nobody will read.
            size = write_experts(layer, folder, [found.get(e, none) for e in range(EXPERTS)])
            for kind in ("x", "picks", "gram"):
                os.unlink(f"{here}.{kind}.npy")
            note = {"layer": layer, "dense": float(sizes[1] / sizes[0]), "expert MiB": size, "seconds": round(time.time() - start)}
            (folder / "note.json").write_text(json.dumps(note))
            print(note, flush=True)
            if layer == last and (only or last < whole.LAYERS - 1):
                return
    outside(runs)


def outside(runs):
    """What follows the last layer."""
    folder, w, ours = OUT / "outside", whole.Original("outside"), whole.Ours("outside")
    folder.mkdir(parents=True, exist_ok=True)
    seen = Catch.seen_by = Seen()
    hidden = [run.mix(ours, runs.pop(0)[1], "final", "hyper_connection_mixer", shares=False)[0][run.fit] for run in [r for r, _ in runs]]
    np.save(FOLDER / "hidden.npy", np.concatenate(hidden).astype(np.float16))
    seen.done()
    sizes = [dense(seen, w, short, folder) for short in ("final.down", "final.up")]
    seen.__dict__.clear()
    size = np.sum([*sizes, head(folder)], 0)
    print({"outside": float(size[1] / size[0])}, flush=True)


def head(folder):
    """The matrix that scores all words, a slice of its rows at a time. All of it would take several times 2 GB."""
    x = np.load(FOLDER / "hidden.npy").astype(np.float32)
    u, mean, parts, bits = factor(x.T @ x / len(x)), x.mean(0), [], 0
    raw = [np.memmap(f, "<u2", "r").reshape(-1, H) for f in sorted((whole.FOLDER / "outside").glob("lm_head.weight.[0-9][0-9]"))]
    for file in raw:
        for at in range(0, len(file), 8192):
            full = whole.wide(np.array(file[at : at + 8192]).reshape(-1)).reshape(-1, H)
            q, s, count = spread(full, u, *RECIPE["mix"], top=7, escape=8)
            held = (s / whole.UNIT).astype(np.float16)
            parts.append((q, held, (full @ mean - (q @ mean) * held[:, 0].astype(np.float32) * np.float32(whole.UNIT)).astype(np.float32)))
            bits += huffman.cost(count, 8) * q.size
    q, s, bias = (np.concatenate(p) for p in zip(*parts))
    np.savez(folder / "head.npz", q=q, s=s, bias=bias)
    return q.size, bits


def error(w, q, scale, x):
    """The size of the change in W x, as a share of W x."""
    want = x @ w.T
    return np.linalg.norm(x @ (q * scale).T - want) / np.linalg.norm(want)


def attempt(layers):
    """What bits buy on the texts that were left out: each matrix rounded on its own, and with spread errors."""
    for at, run, _ in forward(lambda k: True, layers.__contains__):
        if at not in layers:
            continue
        w = whole.Original(at)
        jobs = [(short, w.matrix(short), run.grams[short], run.rest[short], RECIPE[KIND.get(short, "mix")], (7, 8)) for short in whole.matrices(at)]
        gram, picks = run.inputs[run.fit].T @ run.inputs[run.fit] / run.fit.sum(), run.picks[~run.fit]
        for e in (17, 100, 200):
            mine = run.inputs[~run.fit][(picks == e).any(1)]
            jobs += [(f"{e}.{n}", m, gram, mine, RECIPE["expert"], (5, 0)) for n, m in zip(("gate", "up"), w.expert(e)) if len(mine) > 3]
        for name, m, g, x, (step, pull), (top, escape) in jobs:
            u, line = factor(g), f"layer {at} {name:13}"
            usual = {"expert": (1.05, 0.1), "shared": (0.75, 0.05), "mix": (0.65, 0), "in": (0.65, 0), "out": (0.45, 0.05)}
            old = usual["expert" if name[0].isdigit() else KIND.get(name, "mix")]
            for how, (a, b) in (("now", old), ("spread", old), ("spread", (step, pull)), ("spread", (step * 1.3, pull + 0.05))):
                q, s, c = huffman.fit(m, a, b, top=top, escape=escape) if how == "now" else spread(m, u, a, b, top, escape)
                line += f"  {how} {huffman.cost(c, 8):.2f} bits {error(m, q, s, x):.3f}"
            print(line, flush=True)
        if at == max(layers):
            return


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or ["help"]
    if mode == "run":
        main(*map(int, args))
    elif mode in ("experts", "finest"):
        main(only=mode)
    elif mode == "try":
        attempt([int(a) for a in args])
    else:
        raise SystemExit(__doc__)
