"""Weights below 4 bits for MDLA 6.1: the Huffman format that its weight decoder unpacks in hardware.

The compiler writes this format when a network with constant weights is compiled with `--mdla3-wt-pruned`. The
layout here was recovered by compiling matrices that we made up and reading the output. `encode` gives the
compiler's bytes exactly.

A matrix is split over 8 streams. Stream s holds rows 2s and 2s+1 of every 16. A stream has 16 lanes, one for each
column modulo 16. A lane is a run of Huffman codes, highest bit first, followed by its first 8 codes again. It is cut
into pieces of 124 bits, and each piece is stored in 16 bytes behind a 4-bit lane number. A lane's next piece comes
at the weight where the lane runs dry, so all lanes can be decoded side by side, one weight at a time.

The code itself is in the LOAD command: up to 16 values in order of code length, and the lengths minus one. Codes are
canonical. INT8 differs in three ways: tiles have 32 columns and not 64, a lane repeats only its first 4 codes, and one code
can announce a weight in 8 bits. A flat 2-bit code is four values of length 2, and then every matrix of a shape has the same size.
"""

import ctypes

import numpy as np
from native import library, pointer

STREAMS, LANES, PIECE, AGAIN = 8, 16, 124, 8


def order(rows, cols, tile=64):
    """Flat index of each weight, as [stream, weight in the lane, lane]. A tile of INT8 has 32 columns."""
    if rows % 16 or cols % 64:
        raise ValueError("Expected rows in multiples of 16 and columns of 64")
    index = np.arange(rows * cols).reshape(rows // 16, STREAMS, 2, cols // tile, tile // LANES, LANES)
    return index.transpose(1, 0, 3, 2, 4, 5).reshape(STREAMS, -1, LANES)


def lengths(counts, longest=8):
    """The best code lengths up to `longest`, by package-merge. Every value gets a code, even one that never occurs.

    The compiler never uses codes above 8 bits. It gives rare values an escape code instead, which is not needed
    here because a table holds 16 values.
    """
    counts = np.maximum(np.asarray(counts, float), 1e-9)
    single = sorted((c, (i,)) for i, c in enumerate(counts))
    packages = []
    for _ in range(longest):
        merged = sorted(single + packages)
        packages = [(a + b, x + y) for (a, x), (b, y) in zip(merged[::2], merged[1::2])]
    return np.bincount(
        [i for _, x in packages[: len(counts) - 1] for i in x], minlength=len(counts)
    )


def canonical(sizes):
    """Codes for sizes in ascending order."""
    codes = []
    for i, n in enumerate(sizes):
        codes.append((codes[-1] + 1) << (n - sizes[i - 1]) if i else 0)
    if sum(2.0**-n for n in sizes) != 1 or list(sizes) != sorted(sizes):
        raise ValueError("Code lengths must ascend and fill the code space")
    return codes


def table(values, sizes, bits=4):
    """Words 43 to 48 of the LOAD command."""
    canonical(sizes)
    nibbles = [0] * 16
    nibbles[: len(sizes)] = [n - 1 for n in sizes]
    raw = bytes(v & (15 if bits == 4 else 255) for v in values).ljust(16, b"\0")
    halves = [sum(n << 4 * i for i, n in enumerate(nibbles[k : k + 8])) for k in (0, 8)]
    return [
        *halves,
        *(int.from_bytes(raw[k : k + 4], "little") for k in range(0, 16, 4)),
    ]


def encode(q, values, sizes):
    """Encode an integer matrix. Returns the bytes and where each stream starts, with the end last."""
    codes = canonical(sizes)
    size_of, code_of = np.zeros(256, np.int64), np.zeros(256, np.int64)
    known = np.zeros(256, bool)
    at = np.asarray(values) & 255
    size_of[at], code_of[at], known[at] = sizes, codes, True
    if not known[q.astype(np.int64) & 255].all():
        raise ValueError("The matrix holds a value without a code")
    picked = q.reshape(-1)[order(*q.shape)].astype(np.int64) & 255
    out, starts = [], [0]
    for part in picked:
        part = np.concatenate([part, part[:AGAIN]])
        n = size_of[part]
        end = n.cumsum(0)
        pieces = -(-end[-1] // PIECE)
        width = int(pieces.max())
        # A piece is due at the weight whose code uses the last bit of the piece before it.
        due = np.full((width, LANES), len(part) + 1)
        due[0] = -1
        for lane in range(LANES):
            due[1 : pieces[lane], lane] = np.searchsorted(
                end[:, lane], PIECE * np.arange(1, pieces[lane])
            )
        line = np.zeros((LANES, width * PIECE), np.uint8)
        for bit in range(max(sizes)):
            row, lane = np.nonzero(n > bit)
            line[lane, end[row, lane] - n[row, lane] + bit] = (
                code_of[part[row, lane]] >> (n[row, lane] - 1 - bit) & 1
            )
        word = np.zeros((LANES, width, 128), np.uint8)
        word[..., 4:] = line.reshape(LANES, width, PIECE)
        word[..., :4] = np.arange(LANES)[:, None, None] >> np.arange(4) & 1
        # Two lanes that run dry at the same weight are served in order of lane.
        ready = np.argsort(due.T.reshape(-1), kind="stable")[: pieces.sum()]
        stream = np.packbits(
            word.reshape(-1, 128)[ready], axis=1, bitorder="little"
        ).tobytes()
        stream += bytes(len(stream) % 32)
        out.append(stream)
        starts.append(starts[-1] + len(stream))
    return b"".join(out), starts


def pack(q, values, sizes, escape=None):
    """`encode` in C, 50 times as fast. With `escape`, the place of the escape code among the values, the weights are INT8,
    and one without a code of its own is the escape code and then its 8 bits, lowest first."""
    codes, at = canonical(sizes), np.asarray(values) & 255
    size, code = np.zeros(256, np.uint8), np.zeros(256, np.uint16)
    if escape is not None:
        size[:] = sizes[escape] + 8
        code[:] = codes[escape] * 256 + np.packbits(np.unpackbits(np.arange(256, dtype=np.uint8)), bitorder="little").astype(int)
    for k, v in enumerate(at.tolist()):
        if k != escape:
            size[v], code[v] = sizes[k], codes[k]
    q = np.ascontiguousarray(q, np.int8)
    if (
        q.shape[0] % 16
        or q.shape[1] % 64
        or not size[np.unique(q.view(np.uint8))].all()
    ):
        raise ValueError(
            "Expected rows in multiples of 16, columns of 64 and a code for every value"
        )
    out, starts = np.empty(2 * q.size + 65536, np.uint8), np.empty(9, np.int64)
    run = library("huffman").encode
    run.restype = ctypes.c_int64
    n = run(
        pointer(q),
        *q.shape,
        pointer(size),
        pointer(code),
        *((AGAIN, 64) if escape is None else (4, 32)),
        pointer(out),
        pointer(starts),
    )
    return out[:n].tobytes(), starts.tolist()


def book8(count):
    """The same for INT8 with an escape code, whose number of uses is the last of `count`: values, lengths and its place.
    The compiler fills that place in the list of values with one that has no code, and so does this."""
    size, top = lengths(count), len(count) // 2 - 1
    rank = np.argsort(size, kind="stable")
    values = [-top - 1 if k == len(count) - 1 else k - top for k in rank.tolist()]
    return values, size[rank].tolist(), rank.tolist().index(len(count) - 1)


def lanes(words, book, limit):
    """Decode the first `limit` weights of every lane from the words of one stream, as [weight, lane]."""
    words = np.asarray(words).reshape(-1, 16)
    out = np.zeros((limit, LANES), int)
    for lane in range(LANES):
        bits = np.unpackbits(
            words[words[:, 0] & 15 == lane], axis=1, bitorder="little"
        )[:, 4:]
        code = size = n = 0
        for bit in bits.reshape(-1).tolist():
            code, size = code << 1 | bit, size + 1
            if (size, code) in book:
                out[n, lane] = book[size, code]
                code, size, n = 0, 0, n + 1
                if n == limit:
                    break
    return out


def decode(data, starts, shape, values, sizes):
    """The matrix that a set of streams holds. For checks."""
    book = {(n, c): v for v, n, c in zip(values, sizes, canonical(sizes))}
    places, q = order(*shape), np.zeros(shape[0] * shape[1], int)
    for s in range(STREAMS):
        words = np.frombuffer(data[starts[s] : starts[s + 1]], np.uint8)
        q[places[s]] = lanes(words, book, places.shape[1])
    return q.reshape(shape)


def assign(w, scale, best, top, escape):
    """Integers for these row scales, their histogram, and the best scales for them. `best` maps a ratio to an integer."""
    w, scale = np.ascontiguousarray(w, np.float32), scale.astype(np.float32)
    q, count = np.empty(w.shape, np.int8), np.empty(2 * top + 2, np.int64)
    given = pointer(w), *w.shape, pointer(scale), pointer(best), top, int(bool(escape))
    library("huffman").assign(*given, pointer(q), pointer(count))
    return q, count, scale


def fit(w, step, pull, top=5, escape=0, rounds=5):
    """Choose integers that cost few bits, with a scale for each row. Returns (q, scale, histogram).

    `step` is the first scale in units of the row's rms. `pull` is what a bit is worth in units of the squared
    scale: a weight takes a nearby value with a shorter code when that costs less than the bits it saves.

    Values from -top to top have codes. With `escape`, the few weights beyond them are kept as INT8 at the cost of
    an escape code and that many bits. Without it they are clipped, which spoils a matrix that has large outliers.
    The histogram has one more entry for escapes, at the end.
    """
    w = w.astype(np.float32)
    scale = np.sqrt((w * w).mean(1, keepdims=True)) + 1e-12
    for _ in range(
        3 if escape else 0
    ):  # A few outliers must not make the step of their whole row coarse.
        usual = np.abs(w) < 4 * scale
        scale = (
            np.sqrt((w * w * usual).sum(1, keepdims=True) / usual.sum(1, keepdims=True))
            + 1e-12
        )
    scale = scale * step
    values = np.arange(-top, top + 1)
    size = np.append(1 + 1.5 * np.log2(1 + np.abs(values)), 8)
    grid = np.arange(-256 * (top + 1), 256 * (top + 1) + 1) / 256
    for _ in range(rounds):
        best = ((grid[:, None] - values) ** 2 + pull * size[:-1]).argmin(1).astype(
            np.int8
        ) - top
        q, count, scale = assign(w, scale, best, top, escape)
        size = np.append(lengths(count[:-1]), 8) if not escape else lengths(count)
        size = size.astype(float)
    return q, scale, count


def cost(count, escape=0):
    """Average code length in bits for a histogram from `fit`."""
    size = lengths(count).astype(float) if escape else np.append(lengths(count[:-1]), 0)
    if escape:
        size[-1] += escape
    return float((count * size).sum() / count.sum())


def book(count):
    """Values and code lengths for a histogram from `fit` without escapes, shortest code first."""
    count = count[:-1]
    size = lengths(count)
    rank = np.argsort(size, kind="stable")
    return (rank - len(count) // 2).tolist(), size[rank].tolist()
