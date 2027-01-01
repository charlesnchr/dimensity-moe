"""Parse MediaTek's compiled network container.

Every field is a little-endian u32 byte length followed by its payload. A
vector is a u64 count followed by that many length-prefixed elements. A
map stores its keys and values as alternating fields. There are no type tags,
so structure is inferred by requiring an exact fit.
"""

import struct
import sys


def fields(d, a, b):
    """Split [a, b) into length-prefixed fields, or None if it does not fit."""
    out = []
    while a < b:
        if a + 4 > b:
            return None
        n = struct.unpack_from("<I", d, a)[0]
        if a + 4 + n > b:
            return None
        out.append((a + 4, a + 4 + n))
        a += 4 + n
    return out


def parse(d, a, b):
    """Return ('vec'|'rec', children) or ('leaf', (a, b))."""
    size = b - a
    if size in (0, 1, 2, 4, 8):
        return "leaf", (a, b)
    if size > 8 and d[a : a + 4] == bytes(4):
        # A nested archive: a zero word, then its length counted from that field.
        if struct.unpack_from("<I", d, a + 4)[0] == size - 4:
            kids = fields(d, a + 8, b)
            if kids:
                return "arc", kids
    if size >= 8:
        count = struct.unpack_from("<Q", d, a)[0]
        kids = fields(d, a + 8, b) if count <= size else None
        if kids is not None and len(kids) == count:
            return "vec", kids
        if kids is not None and len(kids) == 2 * count and count:
            return "map", kids
    kids = fields(d, a, b)
    if kids and any(y > x for x, y in kids):
        return "rec", kids
    return "leaf", (a, b)


def show(d, a, b, path="", depth=0, out=print):
    kind, body = parse(d, a, b)
    pad = "  " * depth
    if kind == "leaf":
        n = b - a
        if n in (1, 2, 4, 8):
            v = int.from_bytes(d[a:b], "little")
            out(f"{pad}{path} @{a:#x} u{8 * n} {v:#x} ({v})")
        else:
            raw = d[a:b]
            text = raw.decode() if n and all(32 <= c < 127 for c in raw) else None
            out(f"{pad}{path} @{a:#x} bytes[{n}] {text or raw[:32].hex(' ', 4)}")
        return
    out(f"{pad}{path} @{a:#x} {kind}[{len(body)}] {b - a}B")
    for i, (x, y) in enumerate(body):
        show(d, x, y, f"{path}.{i}" if path else str(i), depth + 1, out)


def payloads(d):
    """Yield {buffer id: (offset, size)} for each map of static buffers."""

    def walk(a, b):
        kind, body = parse(d, a, b)
        if kind == "map" and all(y - x == 8 for x, y in body[::2]):
            found = {}
            for (k, _), (x, y) in zip(body[::2], body[1::2]):
                if y - x < 8:
                    continue
                size = struct.unpack_from("<Q", d, x)[0]
                if size == y - x - 8:
                    found[struct.unpack_from("<Q", d, k)[0]] = (x + 8, size)
            if len(found) == len(body) // 2:
                yield found
        elif kind != "leaf":
            for x, y in body:
                yield from walk(x, y)

    return list(walk(*root(d)))


def root(d):
    """A standalone .dla starts with its length; other blobs are used whole."""
    n = struct.unpack_from("<I", d, 0)[0]
    return (4, 4 + n) if 4 + n == len(d) else (0, len(d))


if __name__ == "__main__":
    data = open(sys.argv[1], "rb").read()
    show(data, *root(data))
