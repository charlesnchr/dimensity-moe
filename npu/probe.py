"""Compile one-parameter variants and compare their MDLA instruction words."""

import contextlib
import os
import re
import struct
import tempfile

import numpy as np
from neuron import (
    FULLY_CONNECTED,
    T_FLOAT32,
    Model,
    library,
    set_target,
)

HEAD = re.compile(rb"\x11\x00\x00\xa5\x01\x00\x00\x00")


@contextlib.contextmanager
def quiet():
    """The library logs missing optional backends to the C stdout and stderr."""
    saved = [os.dup(1), os.dup(2)]
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1), os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved[0], 1), os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def code(blob):
    """Return [(offset, words)] for every MDLA stream in a compiled network."""
    found = []
    for m in HEAD.finditer(blob):
        size = struct.unpack_from("<Q", blob, m.start() - 8)[0]
        if size % 4 == 0 and m.start() + size <= len(blob):
            found.append(
                (m.start(), struct.unpack_from(f"<{size // 4}I", blob, m.start()))
            )
    return found


def commands(words):
    """Split a stream into (byte offset, header, body). Bit 7 marks the last command."""
    out, i = [], 0
    while i < len(words) and words[i] >> 24 == 0xA5:
        n = words[i] & 0x7F
        out.append((i * 4, words[i], words[i + 1 : i + 1 + n]))
        i += 1 + n
    return out


def build(model, options=""):
    """Compile for the Dimensity 9500 with the library's chatter silenced."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp, quiet():
        set_target(tmp)
        return model.compile(options)


def dense(n=64, k=32, batch=1, act=0, weights=None, bias=None, options=""):
    lib = library()
    m = Model(lib)
    if weights is None:
        weights = np.arange(n * k, dtype=np.float32).reshape(k, n) / 1000
    if bias is None:
        bias = np.zeros(k, np.float32)
    x = m.operand(T_FLOAT32, (batch, n))
    w = m.operand(T_FLOAT32, (k, n), weights.astype(np.float32))
    b = m.operand(T_FLOAT32, (k,), bias.astype(np.float32))
    y = m.operand(T_FLOAT32, (batch, k))
    m.op(FULLY_CONNECTED, [x, w, b, m.scalar(act)], [y])
    m.finish([x], [y])
    return build(m, options)


def diff(a, b):
    """Describe the words that differ between two streams of equal shape."""
    ca, cb = commands(a), commands(b)
    if [(o, h) for o, h, _ in ca] != [(o, h) for o, h, _ in cb]:
        return "layout differs: " + " ".join(f"{h:x}" for _, h, _ in cb)
    return "  ".join(
        f"u{h >> 12 & 15}[{i}]:{x:x}>{y:x}"
        for (o, h, wa), (_, _, wb) in zip(ca, cb)
        for i, (x, y) in enumerate(zip(wa, wb))
        if x != y
    )
