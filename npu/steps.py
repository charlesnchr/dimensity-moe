"""One network for all layers of a kind, at several widths and numbers of experts. steps.h runs them.

usage: python npu/steps.py nets [NAME...]   compile the shared networks, or only these
       python npu/steps.py take [NAME...]   load them and join.py's networks on the phone, and fetch what take.cpp finds
       python npu/steps.py maps             the constants of all layers, and which words of each network change with the layer
       python npu/steps.py programs         what a loaded network needs to run the others in their place

A step runs the experts of layer n - 1 and the front of layer n. The networks of two layers of a kind differ in nothing but
the addresses of their constants and the code tables of their matrices. The driver sends a new copy of the command list with
every run that has other experts anyway. So one loaded network serves all layers, if the program writes that layer's
addresses first, and further networks for other widths cost little memory.

Even the other widths need no networks of their own. A loaded network runs any program that is written into its command
lists, if no core's part is longer than its own. So only HOSTS are loaded, and the rest are files of some 200 KB. Every
loaded network costs its dummy weights and the kernel's notes about all the memory that it may read, 90 MB in all.

The constants of all layers come from the networks that join.py made, one block for each layer in dense.bits. A word of a
shared network finds its constant there by content: the network is compiled with the constants of a layer that is known.
"""

import bisect
import hashlib
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import compact
import huffman
import join
import mdla
import numpy as np
import phone
import prompt
import whole
from join import MIB, NETS, PHONE
from whole import DIM, LAYERS, VALUES, WIDE, H

# The weights that join.py's networks were made from when take.cpp took them apart, which also serve as dummies.
MADE_FROM = whole.FOLDER / "ours"
SPAN, MOST = join.SPAN, 8  # Tokens in the usual cache, and the most tokens a pass.
SEEN = SPAN - MOST  # How many earlier tokens a step looks back at.
# The same for `looks`, whose places hold what the CPU chose from a longer text, see sights.h. Most passes get by with the first
# number. With 4,088 the network fails with error 5.
PLACES = {"": 3576, ".more": 5624}
# Slots for experts at each width. With more, the program drops the last tokens of the pass.
SLOTS = {
    2: (7, 8, 10, 12, 14, 16),
    3: (9, 11, 13, 15, 18, 20, 24),
    4: (12, 14, 17, 20, 22, 24, 26, 32),
    6: (15, 17, 19, 21, 24, 26, 28, 31, 34, 38, 44),
    8: (18, 21, 24, 27, 30, 33, 35, 38, 42, 46, 56),
}  # fmt: skip
# The networks of a kind that are also made from a layer of each other group, to see what differs between layers. The first
# would do, but two tokens have a table that no other number has.
PATTERNS = ((4, 12), (2, 7))
ENDS = (4, 8)  # The widths of the networks for the first two steps, which have weights of their own.
HOSTS = {(8, 30), (8, 56)}  # The networks for many layers that the phone loads. steps.h lets them run the others' programs.
FOR_PROMPTS = ("light", "heavy")  # Networks of prompt.py that run in the same hosts.
WAY = {"WAY": "39", "PARTS": "4"}  # The layout of the graph that runs fastest, see layer.cpp.
# The layers that the networks are compiled from. Those of join.py differ between these groups of layers in a few operations.
GROUPS = {
    "delta": {5: [n for n in range(2, 16) if n % 4 != 3], 16: [n for n in range(16, LAYERS) if n % 4 != 3 and n not in whole.TAPS], 20: list(whole.TAPS)},
    "attention": {7: [3, 7, 11, 15], 19: [19, 23, 27, 31, 35, 39]},
}  # fmt: skip
# In texts beyond the usual cache, an attention layer has two networks, and the CPU chooses between them what each token looks at.
# `asks` runs the experts of the layer before and mixes the streams, and `looks` does all the rest.
GROUPS |= {"asks": GROUPS["attention"], "looks": GROUPS["attention"]}
SYMBOLS = ("r_in", "r_out", "x_in", "x_out", "share_in", "share_out", "given", "scales", "own", "kept", "score", "cosine", "sine", "empty", "tap", "words", "past", "lately", "hidden", "scores", "rows_in", "rows_out", "r_mid", "x_mid", "share_mid", "asked", "index", "mask")  # fmt: skip
KEPT = {"flat": 0, "update": 131072, "keys": 196608, "rate": 262144, "back": 266240, "size": 270336}
# The large matrices of a kind, under the names and in the order of prompt.MATRICES. A shared network has dummies for them.
LARGE = {
    "delta": (*whole.MIX, "delta.qkv", "delta.z", "delta.out", *whole.SHARED),
    "attention": (*whole.MIX, "attention.in", "attention.out", *whole.SHARED),
    "asks": ("attn.down", "attn.up", *whole.SHARED),
    "looks": ("mlp.down", "mlp.up", "attention.in", "attention.out"),
}
ON_CHIP = 0x200000  # Addresses / 32 below this are on the chip and the same in every network.
FIELDS = {("bias", 13, 8), ("bias", 14, 6), ("bias", 15, 8), ("load", 33, 25), ("load", 43, 25), ("load", 43, 34), ("load", 45, 25), ("load", 45, 36), ("load", 65, 56), ("load2", 22, 18), ("store", 27, 12), ("store", 33, 12)}  # fmt: skip


def named(kind, tokens, slots):
    return f"{kind}.{tokens}.{slots}"


def places(name):
    return PLACES[".more" if name.endswith(".more") else ""]


def is_host(kind, b, slots, name):
    # The smaller ones of `looks` run in looks.8.0.more. The larger ones run alone. In looks.4.0.more's lists looks.6.0.more gave the
    # right result, and then the chip hung in the next network, whichever it was, until error 5.
    return (b, slots) in HOSTS or name.endswith(".more")


def entries(kind, b, slots, name=""):
    """The inputs and outputs of a step in the order of the graph: (in or out, symbol, offset, size). `scales` has 6 KiB for
    each slot, `given` 256 bytes."""
    into, out = [("r_in", 0, 8 * H * b)], []
    if kind == "looks":
        into = [("r_mid", 0, 8 * H * b), ("x_mid", 0, 2 * H * b), ("share_mid", 0, 8 * b), ("cosine", 0, 2 * b * WIDE), ("sine", 0, 2 * b * WIDE)]
        into += [("mask", 0, 2 * b * (places(name) + (b + 7) // 8 * 8)), *(("own", 512 * max(PLACES.values()) * k, 512 * places(name)) for k in range(4))]
        out = [("score", 0, 512 * b), ("r_out", 0, 8 * H * b), ("x_out", 0, 2 * H * b), ("share_out", 0, 8 * b), *(("kept", 16384 * k, 512 * b) for k in range(4))]
        return [("in", *e) for e in into] + [("out", *e) for e in out]
    if kind != "first":
        into += [("x_in", 0, 2 * H * b), ("share_in", 0, 8 * b)]
        into += [("given", 256 * k, 2 * b) for k in range(slots)]
        into += [("scales", 6144 * k + at, size) for k in range(slots) for at, size in ((0, 1024), (1024, 1024), (2048, 4096))]
    if kind == "words":
        into += [("words", 0, 2 * H * b), ("past", 0, 8 * H * 9)]
    if kind == "last":
        size = 2 * b * 248320 // join.SLICES
        out = [("hidden", 0, 2 * H * b), *(("scores", k * size, size) for k in range(join.SLICES))]
    elif kind == "asks":
        into.append(("index", 0, 2 * 5 * DIM * H))
        out = [("r_mid", 0, 8 * H * b), ("x_mid", 0, 2 * H * b), ("share_mid", 0, 8 * b), ("asked", 0, 2 * 5 * DIM * b)]
    else:
        out += [("score", 0, 512 * b), ("r_out", 0, 8 * H * b), ("x_out", 0, 2 * H * b), ("share_out", 0, 8 * b)]
        if kind == "attention":
            into += [("cosine", 0, 2 * b * WIDE), ("sine", 0, 2 * b * WIDE), ("empty", 0, 2 * SEEN)]
            into += [("own", 512 * SPAN * k, 512 * SEEN) for k in range(4)]
            out += [("kept", 16384 * k, 512 * b) for k in range(4)]
        else:
            into += [("own", 0, 2 * VALUES * DIM * DIM), ("own", MIB, 2 * 3 * 8192)]
            sizes = {"flat": 2 * b * 8192, "update": 2 * VALUES * b * DIM, "keys": 2 * VALUES * b * DIM, "rate": 2 * VALUES * b, "back": 2 * VALUES * b * b}
            out += [("kept", KEPT[k], size) for k, size in sizes.items()]
        if kind == "delta":
            out.append(("tap", 0, 2 * H * b))
        if kind == "words":
            out.append(("lately", 0, 8 * H * b))
    return [("in", *e) for e in into] + [("out", *e) for e in out]


def plan(kind, b, slots, name=""):
    """The same as a plan for a session, with a buffer for each symbol. r, x and share alternate between two."""
    names = {"r_in": "r0", "r_out": "r1", "x_in": "x0", "x_out": "x1", "share_in": "share0", "share_out": "share1", "r_mid": "r2", "x_mid": "x2", "share_mid": "share2"}
    return "".join(f"{way} {names.get(s, s)} {at} {size}\n" for way, s, at, size in entries(kind, b, slots, name))


def net(kind, b, slots, layer, name):
    """Compile a step with the constants of `layer`. Its experts are never used, so they only have to tell their loads apart."""
    folder = NETS / f"step.{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.iterdir():
        f.unlink()
    if kind not in ("first", "looks"):
        join.experts_in(folder, layer - 1, [])
        for k in range(3 * slots):
            prompt.thin((H, 512) if k % 3 == 2 else (512, H), k).tofile(folder / f"slot.{k}.q4")
    if kind == "last":
        join.last_in(folder)
    else:
        join.front_in(folder, layer)
        (folder / "faint").touch()  # The floor in the norms does no harm where it does not count.
        if kind == "delta":
            (folder / "tap").touch()
        else:
            (folder / "tap").unlink(missing_ok=True)
    if kind == "words":
        join.words_in(folder)
    for name_ in LARGE.get(kind, ()):  # The program reads the real ones elsewhere, so these only have to be told apart.
        rows = len(np.fromfile(folder / f"{name_}.scale.f16", "<f2"))
        q = np.fromfile(folder / f"{name_}.q4", np.int8).reshape(rows, -1)
        prompt.thin(q.shape, matrix_number(name_)).tofile(folder / f"{name_}.q4")
    part = {"first": "front", "looks": "looks", "delta": f"step:{slots}", "attention": f"turn:{slots}"}.get(kind, f"{kind}:{slots}")
    made = compact.network(part, b, f"shared.{name}", f"{compact.SMALL} {compact.CORES}", folder, CONTEXT=str(places(name) if kind == "looks" else SEEN), **WAY)
    made.replace(PHONE / f"{name}.net")
    (PHONE / f"{name}.plan").write_text(plan(kind, b, slots, name))
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    return name, (PHONE / f"{name}.net").stat().st_size


def patterns(kind):
    return [(b, slots if kind != "looks" else 0) for b, slots in PATTERNS]


def matrix_number(name):
    return prompt.MATRICES.index(prompt.SAME.get(name, name))


def wanted():
    """Every network as (kind, tokens, slots, layer, name). The first of a kind also comes from a layer of each other group.
    The phone loads either those for `attention` or, for long texts, `asks` and `looks`."""
    jobs = []
    for b, sizes in SLOTS.items():
        for kind, groups in GROUPS.items():
            for slots, (at, layer) in itertools.product(sizes if kind != "looks" else (0,), enumerate(groups)):
                if not at or (b, slots) in patterns(kind):
                    jobs.append((kind, b, slots, layer, named(kind, b, slots) + (f".of{layer}" if at else "")))
                    if kind == "looks" and not at:
                        jobs.append((kind, b, slots, layer, named(kind, b, slots) + ".more"))
        if b in ENDS:
            jobs += [("first", b, 0, 0, named("first", b, 0)), ("words", b, sizes[-1], 1, named("words", b, sizes[-1]))]
    top = max(SLOTS)
    return [*jobs, ("last", top, SLOTS[top][-1], LAYERS, named("last", top, SLOTS[top][-1]))]


def nets(only):
    jobs = [j for j in wanted() if not only or j[4] in only]
    # Networks for many layers find their constants by content, so they need the weights that join.py's had.
    for some, weights in (([j for j in jobs if j[0] in LARGE], MADE_FROM), ([j for j in jobs if j[0] not in LARGE], whole.OURS)):
        with mock.patch.object(whole, "OURS", weights), ThreadPoolExecutor(2) as pool:
            for name, size in pool.map(lambda j: net(*j), some):
                print(f"{name:20} {size / 1e6:5.1f} MB", flush=True)


class Taken:
    """What take.cpp found in a loaded network."""

    def __init__(self, path, twins=False):
        """`twins` allows cores with the same program, whose places then have no names of their own."""
        raw = np.fromfile(f"{path}.words", "<u4")
        count, self.base, self.size, entries = raw[:4].tolist()
        sizes, at = raw[4 : 4 + count].tolist(), 4 + count
        self.lists = []
        for n in sizes:
            self.lists.append(raw[at : at + n])
            at += n
        self.entries = []
        for _ in range(entries):
            n = int(raw[at])
            self.entries.append(raw[at + 1 : at + 1 + 3 * n].reshape(-1, 3).tolist())
            at += 1 + 3 * n
        small, first = np.fromfile(f"{path}.small", np.uint8), 0
        self.pieces = []  # What is known of the constants, as (address, bytes).
        for a, n in raw[at + 1 : at + 1 + 2 * int(raw[at])].reshape(-1, 2).tolist():
            self.pieces.append((a, small[first : first + 32 * n]))
            first += 32 * n
        self.reads = {}  # How much of a constant is surely read, up to 16 bytes. What follows may be left over from the compiler.
        self.loads, self.words = [], []  # Compressed loads as (list, place, body), and other addresses of constants as (list, place, address).
        orders = []
        for number, words in enumerate(self.lists):
            w = words.tolist()
            orders.append([(op, len(body)) for _, op, body in mdla.commands(w)])
            for at, op, body in mdla.commands(w):
                place, name = at // 4 + 1, mdla.NAMES.get(op, op)
                if name == "load" and len(body) == 65:
                    self.loads.append((number, place, body))
                for k in range(len(body)):
                    if (name, len(body), k) in FIELDS and self.base <= body[k] < self.base + self.size:
                        self.words.append((number, place + k, body[k]))
                        self.reads[body[k]] = min(16, 2 * body[4] or 16) if (name, len(body)) == ("bias", 13) else 4 if name == "load2" else 8
            found = {p for n, p, _ in self.words if n == number} | {p + k for n, p, _ in self.loads if n == number for k in range(34, 43)}
            other = [p for p in np.flatnonzero((words >= self.base) & (words < self.base + self.size)).tolist() if p not in found]
            if other:
                raise ValueError(f"{path}: {len(other)} more words of list {number} look like addresses, the first at {other[:5]}")

        # The compiler gives the same programs to the cores in any order. Number them by what they do.
        rank = {number: k for k, number in enumerate(sorted(range(count), key=lambda n: orders[n]))}
        busy = [o for o in orders if o]
        if len({tuple(o) for o in busy}) < len(busy) and not twins:
            raise ValueError(f"{path}: two cores have the same program")
        self.places = [(rank[n], p) for n, p, _ in self.words]
        self.load_places = [(rank[n], p) for n, p, _ in self.loads]

    def content(self, address, size=64):
        a, data = self.pieces[bisect.bisect_right(self.pieces, address, key=lambda p: p[0]) - 1]
        return data[(address - a) * 32 : (address - a) * 32 + size].tobytes()

    def known(self):
        """{place in the programs: address} of the constants, and {place: body} of the matrices that are no routed expert's."""
        return dict(zip(self.places, (a for _, _, a in self.words))), {p: b for p, (_, _, b) in zip(self.load_places, self.loads) if not is_expert(b)}


def is_expert(body):
    return body[25] & 0xFF == 0xC5


FOUND, HERE = Path("build/npu/work/take"), f"{phone.REMOTE}/take"
SENT = Path("build/npu/work/sent")
CHAT = f"{phone.REMOTE}/chat"


def based_on(name):
    """The network on the phone that a new one is sent as a patch of."""
    kind, _, _, *rest = name.split(".")
    if rest and rest[0].startswith("of"):
        return rest[0][2:]
    return {"first": "0", "words": "1", "last": str(LAYERS), "delta": "5"}.get(kind, "7")


def shared(only):
    """Send the shared networks and take them apart."""
    from converse import differ, pointer

    make, names = differ(), [j[4] for j in wanted() if not only or j[4] in only]
    for name in names:
        _, there = phone.shell(f"cd {CHAT} && md5sum {name.split('.')[0]}.*.net 2>/dev/null", 100)
        if hashlib.md5((PHONE / f"{name}.net").read_bytes()).hexdigest() in there:
            continue
        # The closer the network on the phone, the smaller the patch. A copy of what was sent before is closest.
        before = SENT / f"{name}.net"
        like = next(j[4] for j in wanted() if j[0] == name.split(".")[0])  # The first of a kind has most in common with the rest.
        base = next((n for n in (name, like) if (SENT / f"{n}.net").exists() and hashlib.md5((SENT / f"{n}.net").read_bytes()).hexdigest() in there), None)
        old = (SENT / f"{base}.net" if base else PHONE / f"{(base := based_on(name))}.net").read_bytes()
        new = (PHONE / f"{name}.net").read_bytes()
        out = np.empty(len(new) + 4096, np.uint8)
        patch = FOUND / f"{name}.net.patch"
        out[: make(old, len(old), new, len(new), pointer(out))].tofile(patch)
        print(f"{name:20} {patch.stat().st_size / 1e6:5.1f} MB to send", flush=True)
        phone.adb("push", str(patch), str(PHONE / f"{name}.plan"), f"{HERE}/", timeout=300)
        patch.unlink()
        # With each patch the first bytes are checked, and take.cpp would fail to load a broken network.
        _, text = phone.shell(f"cd {HERE} && cp ../chat/{base}.net {name}.net && LD_LIBRARY_PATH=../lib ./patch {name}.net && md5sum {name}.net", 60)
        if hashlib.md5(new).hexdigest() not in text:
            raise ConnectionError(f"{name} did not arrive: {text}")
        phone.shell(f"cd {HERE} && rm -f {name}.net.patch && mv {name}.net {name}.plan {CHAT}/")
        SENT.mkdir(exist_ok=True)
        before.write_bytes(new)
    fetch(names, "entries")


def fetch(names, how):
    """Run take.cpp for these networks and get the results."""
    phone.wait_idle()
    for some in itertools.batched(names, 8):
        run = " && ".join(f"LD_LIBRARY_PATH=../lib timeout 60 ../take/take {n}.net {n}{'0' * (n in FOR_PROMPTS)}.plan ../take/{n} {how}" for n in some)
        code, text = phone.shell(phone.held(f"cd {CHAT} && {run}"), 300)
        print("\n".join(ln for ln in text.splitlines() if "note:" not in ln or "left" in ln), flush=True)
        if code or "FAIL" in text:
            raise RuntimeError(text[-500:])
        for n in some:
            phone.adb("pull", f"{HERE}/{n}.words", f"{HERE}/{n}.small", str(FOUND), timeout=300)


def take(only):
    FOUND.mkdir(exist_ok=True)
    phone.library()
    phone.shell(f"mkdir -p {HERE}")
    phone.adb("push", "build/npu/push/take", "build/npu/push/patch", f"{HERE}/")
    phone.shell(f"chmod 700 {HERE}/take {HERE}/patch")
    rest = [n for n in only if n not in (*FOR_PROMPTS, "layers")]
    if rest or not only:
        shared(rest)
    if some := [n for n in FOR_PROMPTS if not only or n in only]:
        fetch(some, "entries")
    if not only or only == ["layers"]:
        fetch([str(n) for n in range(LAYERS + 1)], "pool")


class Layer:
    """The constants of one step as they lie in its block of dense.bits. The small ones come from the network that join.py made
    for that layer, except the scales and biases of the large matrices. Those and the matrices are of the weights in use."""

    def __init__(self, n):
        self.taken = t = Taken(FOUND / str(n))
        self.words, _ = t.known()
        front = [*whole.MIX, *(whole.ATTENTION if whole.full(n) else whole.DELTA)] if n < LAYERS else []
        used = [(n, k) for k in front] + [(n - 1, k) for k in (whole.SHARED if n else ())]
        small = {a: bytearray(data.tobytes()) for a, data in t.pieces} if 1 < n < LAYERS else {}
        self.pieces, parts, at = [], [], 0
        self.table = np.zeros((len(prompt.MATRICES), 16), "<u4")
        for layer, name in used:
            if small and whole.OURS != MADE_FROM:
                replace(small, factors(MADE_FROM, layer, name), factors(whole.OURS, layer, name))
        for a, data in sorted(small.items()):
            # The hardware wants most of them at multiples of 1,024 bytes. So each keeps its place within a page.
            parts.append(bytes(32 * ((a - at) % 128)))
            at += (a - at) % 128
            self.pieces.append((a, len(data) // 32, at))
            parts.append(bytes(data))
            at += len(data) // 32
        for layer, name in used:
            with np.load(whole.OURS / str(layer) / f"{name}.npz") as f:
                q = f["q"]
            inside = np.abs(q.astype(np.int16)) <= 7
            values, size, escape = huffman.book8(np.append(np.bincount(q[inside].astype(int) + 7, minlength=15), q.size - inside.sum()))
            data, starts = huffman.pack(q, values, size, escape)
            self.table[matrix_number(name)] = [*(at + s // 32 for s in starts), *huffman.table(values, size, 8), escape << 19 | 7 << 16]
            parts.append(data)
            at += len(data) // 32
        self.data = b"".join(parts)

    def moved(self, address):
        """Where in the block a small constant of the original lies, / 32."""
        a, size, at = self.pieces[bisect.bisect_right(self.pieces, address, key=lambda p: p[0]) - 1]
        if not a <= address < a + size:
            raise ValueError("This constant is not kept")
        return at + address - a


def factors(weights, layer, name):
    """The scale and the bias of a large matrix, one behind the other as the compiler puts them."""
    with np.load(weights / str(layer) / f"{name}.npz") as f:
        s, bias = f["s"].astype(np.float32), f["bias"]
    out = 2 if name in ("delta.out", "shared.down", "attention.out") else 1  # See `large` in join.py.
    scale = (s[:, 0] * np.float32(whole.UNIT) / whole.UNIT * out * (np.sqrt(DIM) if name == "delta.out" else 1)).astype(np.float16)
    return scale.tobytes() + (bias * out / scale.astype(np.float32)).astype(np.float16).tobytes()


def replace(small, old, new):
    found = [(data, at) for data in small.values() if (at := data.find(old)) >= 0]
    if len(found) != 1 or found[0][0].find(old, found[0][1] + 1) >= 0:
        raise ValueError(f"The factors of a matrix lie in {len(found)} places")
    data, at = found[0]
    data[at : at + len(old)] = new


def alike(a, b):
    """How many pieces of 32 bytes two contents share before 32 in a row that differ. The compiler leaves gaps in some
    constants and does not clear them, so equal constants need not be equal everywhere."""
    n = min(len(a), len(b)) // 32
    same = (np.frombuffer(a, "V32", n) == np.frombuffer(b, "V32", n)).tolist()
    count = missed = 0
    for one in same:
        count, missed = count + one, 0 if one else missed + 1
        if missed == 32:
            break
    return count


def roles(shared, layer, others):
    """For each constant that a shared network points at, the place in the programs of `layer`'s own network that points at
    the same content, and how far behind that the constant begins. None if that network has no such content. Several places
    can have it. `others`, layers of the same group, settle which one is meant or show that it does not matter. If they do
    not, a ValueError takes the place of the answer, because it may not be needed."""
    own, first, index = layer.taken, {}, {}
    for place, a in layer.words.items():
        first.setdefault(a, place)
    marks = sorted(first)
    for a, data in own.pieces:
        for k in range(0, len(data) // 32 * 32, 32):
            index.setdefault(data[k : k + 32].tobytes(), []).append(a + k // 32)
    out = []
    for _, _, a in shared.words:
        want, good = shared.content(a, 65536), []
        for b in index.get(want[:32], []):
            k = bisect.bisect_right(marks, b) - 1
            if k >= 0:
                good.append((alike(want, own.content(b, 65536)), marks[k] - b, first[marks[k]]))
        most = max((g[0] for g in good), default=0)
        good = sorted((-d, p) for n, d, p in good if n == most)
        if len(good) > 1 and any(len({o.taken.content(o.words[p] + d, 32) for d, p in good}) > 1 for o in others):
            exact = [g for g in good if not g[0]]
            if len(exact) != 1:
                out.append(ValueError(f"It is not clear which constant lies at {a:x}: {good[:5]}"))
                continue
            good = exact
        out.append((good[0][1], good[0][0]) if good else None)
    return out


def maps():
    """dense.bits and dense.index with the constants of all layers, and NAME.map for each shared network. See steps.h."""
    layers, at, index = {}, 0, []
    with (PHONE / "dense.bits").open("wb") as out, ProcessPoolExecutor(3) as pool:
        for n, layer in enumerate(pool.map(Layer, range(LAYERS + 1))):
            layers[n] = layer
            index += [np.array([at, len(layer.data)], "<u8").tobytes(), layer.table.tobytes()]
            room = -(-len(layer.data) // 4096) * 4096
            out.write(layer.data.ljust(room, b"\0"))
            at += room
            del layer.data
    (PHONE / "dense.index").write_bytes(b"".join(index))
    print(f"constants of all layers: {at / 1e6:.0f} MB")
    for kind, groups in GROUPS.items():
        for b in SLOTS:
            shared_maps(kind, b, layers, groups)
    for kind, n in (("first", 0), ("words", 1), ("last", LAYERS)):
        for name in (j[4] for j in wanted() if j[0] == kind):
            write_map(name, kind, [n], [], [], np.zeros((1, 0), "<u4"), np.zeros((1, 0, 16), "<u4"))


def shared_maps(kind, b, layers, groups):
    """The maps of all networks of one kind and width."""
    names = [j[4] for j in wanted() if j[0] == kind and j[1] == b]
    (first, members), *rest = groups.items()
    some = [Taken(FOUND / named(kind, *p)) for p in patterns(kind)]
    all_twins = [{n: Taken(FOUND / f"{named(kind, *p)}.of{n}") for n, _ in rest} for p in patterns(kind)]
    pattern, twins = some[0], all_twins[0]
    where = roles(pattern, layers[first], [layers[n] for n in members if n != first])
    # What a place in the programs of the first group's layers is called in the other groups.
    names_there = {}
    # What is the same in the networks from all layers is no layer's constant, and each network keeps its own. Some depend on
    # the number of tokens, so those of join.py's networks would be too short.
    start = lambda t: {p: t.content(a, t.reads[a]) for p, (_, _, a) in zip(t.places, t.words)}
    owns = [{p: c for p, c in start(one).items() if all(start(t)[p] == c for t in others.values())} for one, others in zip(some, all_twins)]
    own, numbers = owns[0], {c for o in owns for c in o.values()}
    for n, others in rest:
        there = roles(twins[n], layers[n], [layers[m] for m in others if m != n])
        same = dict(zip(twins[n].places, there))
        for place, role in zip(pattern.places, where):
            if place in own:
                continue
            if not isinstance(role, tuple) or not isinstance(same[place], tuple):
                raise ValueError(f"{kind}: the constant at {place} differs between layers {first} and {n} and is not in their own networks: {role}, {same[place]}")
            names_there.setdefault((n, role[0]), (same[place][0], same[place][1] - role[1]))
    for name in names:
        if ".of" in name:
            continue
        net = Taken(FOUND / name)
        mine = roles(net, layers[first], [layers[n] for n in members if n != first])
        kept = []
        for w, role in zip(net.words, mine):
            if net.content(w[2], net.reads[w[2]]) in numbers:
                continue
            if not isinstance(role, tuple):
                raise ValueError(f"{name}: a constant at {w[2]:x} is not known: {net.content(w[2], 32).hex()}. {role}")
            kept.append((w, role))
        loads = [(ld, k) for ld in net.loads if not is_expert(ld[2]) and (k := dummy(ld[2])) is not None]
        if {k for _, k in loads} != {matrix_number(m) for m in LARGE[kind]}:
            raise ValueError(f"{name} has the matrices {sorted(k for _, k in loads)}")
        steps = sorted((n, group) for group, some in groups.items() for n in some)
        values, tables = [], []
        for n, group in steps:
            layer = layers[n]
            if set(layer.words) != set(layers[group].words):
                raise ValueError(f"The networks of layers {n} and {group} differ in more than constants")
            line = []
            for _, (place, behind) in kept:
                if group != first:
                    place, more = names_there[group, place]
                    behind += more
                line.append(layer.moved(layer.words[place] + behind))
            values.append(line)
            tables.append([layer.table[k] for _, k in loads])
        write_map(name, kind, [n for n, _ in steps], [w for w, _ in kept], [ld for ld, _ in loads], np.array(values, "<u4"), np.array(tables, "<u4"))


def dummy(body):
    """The number of the matrix that a load of a shared network stands for. None for the small ones with which `gather` in
    layer.cpp adds channels. They depend on nothing but the number of tokens."""
    size = prompt.sizes(body)
    if sum(size) < 1000:
        return None
    digit = [round((x / np.median(size[4:]) - 1) / 0.028) for x in size[:4]]
    return sum(d * 4**k for k, d in enumerate(digit))


def write_map(name, kind, steps, words, loads, values, tables):
    """NAME.map is u32: tokens, slots, steps, words that point at an input or output, words that point at a constant, loads
    of a matrix that is no routed expert's, lists, then the length of every list and the number of every step. Next come
    3 * slots loads of experts as (list, place of the body), and the three groups of words above: (list, place, symbol,
    offset / 32), (list, place, its own address less that of the network's constants) and (list, place of the body).
    Last, for each step: the offset / 32 of each constant in the layer's block, and 16 words for each load, which are the
    offsets of its 8 streams and of their end, 6 words of code table, and the bits of the escape code."""
    net = Taken(FOUND / name)
    _, tokens, slots, *_ = name.split(".")
    slots = int(slots)
    order = prompt.numbered_places([(n, p, b) for n, p, b in net.loads if is_expert(b)], 3 * slots) if slots else []
    into = []
    for (_, symbol, at, _), found in zip(entries(kind, int(tokens), slots, name), net.entries):
        if not found:
            print(f"note: {name} does not use {symbol} at {at}")
        into += [(n, p, SYMBOLS.index(symbol), at // 32 + d) for n, p, d in found]
    head = [int(tokens), slots, len(steps), len(into), len(words), len(loads), len(net.lists), *map(len, net.lists), *steps]
    body = [*order, *into, *((n, p, a - net.base) for n, p, a in words), *((n, p) for n, p, _ in loads)]
    parts = [np.array(head, "<u4"), np.array([x for row in body for x in row], "<u4")]
    parts += [part for v, t in zip(values, tables) for part in (v.reshape(-1), t.reshape(-1))]
    np.concatenate(parts).astype("<u4").tofile(PHONE / f"{name}.map")
    print(f"{name:20} {len(into)} words for inputs and outputs, {len(words)} for constants, {len(loads)} matrices, {len(steps)} layers", flush=True)


def places_of(m):
    """Every word of a network's programs that steps.h writes before a run, as {(list, place)}, from its map."""
    _, slots, steps, into, words, loads, lists = m[:7].tolist()
    at, found = 7 + lists + steps, set()
    for count, width, body in ((3 * slots, 2, True), (into, 4, False), (words, 3, False), (loads, 2, True)):
        for n, p in m[at : at + count * width].reshape(-1, width)[:, :2].tolist():
            found |= {(n, p + k) for k in range(34, 43)} if body else {(n, p)}
        at += count * width
    return found


def program(t, changing):
    """The programs of a network that is taken apart, with all that they read besides what steps.h gives them, as u32. First
    the number of lists, the words that point at its own constants and at its scratch memory, how much of that they may use
    and the length of the constants, both / 32. Then the length of every list without its end of zeros, both groups of words
    as (list, place, offset / 32), all lists, and the constants."""
    everything = sorted({a for _, _, a in t.words} | {b[k] for _, _, b in t.loads for k in range(34, 43)} | {t.base + t.size})
    own = [(n, p, a) for n, p, a in t.words if (n, p) not in changing]
    parts = {a: min(everything[bisect.bisect_right(everything, a)] - a, 2048) for _, _, a in own}  # Up to the next one, or 64 KB.
    for n, p, b in t.loads:
        if (n, p + 34) not in changing:
            own += [(n, p + k, b[k]) for k in range(34, 43)]
            parts[b[34]] = max(parts.get(b[34], 0), b[42] - b[34])
    moved, data = {}, bytearray()
    for a, size in sorted(parts.items()):
        # The hardware wants most of them at multiples of 1,024 bytes. So each keeps its place within a page.
        data += bytes(32 * ((a - t.base - len(data) // 32) % 128))
        content = t.content(a, 32 * size)
        moved[a, a + size] = len(data) // 32
        data += content.ljust(32 * size, b"\0")
    where = lambda a: next(at + a - x for (x, end), at in moved.items() if x <= a <= end)
    known, spill, used = {(n, p) for n, p, _ in t.words}, [], []
    for number, words in enumerate(t.lists):
        used.append(0)
        for at, op, body in mdla.commands(words.tolist()):
            place, name = at // 4 + 1, mdla.NAMES.get(op, op)
            used[-1] = place + len(body)
            for k, a in enumerate(body):
                if (name, len(body), k) in FIELDS and a >= ON_CHIP and (number, place + k) not in known | changing:
                    spill.append((number, place + k, a))
    lowest = min((a for *_, a in spill), default=0)
    room = max((a - lowest for *_, a in spill), default=0)
    if room * 32 > 4 * MIB:  # Up to 2.3 so far. More would mean that these are other addresses.
        raise ValueError(f"The program keeps {room * 32 / MIB:.1f} MiB in memory, which is more than expected")
    head = [len(used), len(own), len(spill), room + 8192 if spill else 0, len(data) // 32, *used]
    head += [x for n, p, a in own for x in (n, p, where(a))] + [x for n, p, a in spill for x in (n, p, a - lowest)]
    return np.concatenate([np.array(head, "<u4"), *(words[:n] for words, n in zip(t.lists, used)), np.frombuffer(bytes(data), "<u4")])


def rows_map(name):
    """The map of one of prompt.py's two networks for experts, which run in the same hosts. They have no constants, and no
    layer of their own. Returns the network, taken apart, and the map."""
    t = Taken(FOUND / name, twins=True)
    known = [ln.split() for ln in (PHONE / "wide.loads").read_text().splitlines() if ln.split()[0] == name]
    where = {tuple(prompt.sizes(b)): (n, p) for n, p, b in t.loads}
    loads = [where[tuple(map(int, size))] for _, _, *size in sorted(known, key=lambda k: int(k[1]))]
    into = []
    for line, found in zip((PHONE / f"{name}0.plan").read_text().splitlines(), t.entries, strict=True):
        way, _, at, _ = line.split()
        into += [(n, p, SYMBOLS.index(f"rows_{way}"), int(at) // 32 + d) for n, p, d in found]
    if len(set(loads)) != len(t.loads) or len(loads) % 3 or t.words:
        raise ValueError(f"{name} is not what steps.h expects")
    head = [prompt.WIDE, len(loads) // 3, 0, len(into), 0, 0, len(t.lists), *map(len, t.lists)]
    return t, np.array([*head, *(x for row in (*loads, *into) for x in row)], "<u4")


def programs():
    """NAME.program for each network that the phone does not load. A name with a program needs no NAME.net there."""
    for name in FOR_PROMPTS:
        t, m = rows_map(name)
        m.tofile(PHONE / f"{name}.map")
        out = program(t, places_of(m))
        out.astype("<u4").tofile(PHONE / f"{name}.program")
        print(f"{name:20} {out.size * 4 / 1e3:5.0f} KB, {out[2]} words for scratch memory")
    for kind, b, slots, _, name in wanted():
        if kind not in GROUPS or ".of" in name or is_host(kind, b, slots, name):
            (PHONE / f"{name}.program").unlink(missing_ok=True)
            continue
        out = program(Taken(FOUND / name), places_of(np.fromfile(PHONE / f"{name}.map", "<u4")))
        out.astype("<u4").tofile(PHONE / f"{name}.program")
        print(f"{name:20} {out.size * 4 / 1e3:5.0f} KB, {out[1]} words for its own constants of {out[4] * 32 / 1e3:.0f} KB, {out[2]} for scratch memory", flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or ["help"]
    if mode == "nets":
        nets(args)
    elif mode == "take":
        take(args)
    elif mode == "maps":
        maps()
        programs()
    elif mode == "programs":
        programs()
    else:
        raise SystemExit(__doc__)
