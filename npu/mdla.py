"""Assemble MDLA 6.1 dense layers from shapes alone.

The field meanings were recovered by compiling variants of small graphs and
comparing words. `dense` covers layers of at least 128 rows whose weights fit
the on-chip buffer. The compiler buffers shorter layers differently and splits
larger ones by output channel. Neither is modelled here.

A command is one header word followed by its body:
    0xA5 << 24 | position << 12 | opcode << 7 | body length in words
"""

import struct

CFG, BIAS, LOAD, CONV, ACTIVATION, STORE = 0, 1, 2, 4, 5, 9
NAMES = {0: "cfg", 1: "bias", 2: "load", 3: "load2", 4: "conv", 5: "act", 9: "store"}

# Fields the driver fills in from the relocation table, by (opcode, word).
WEIGHT_ADDRESS, INPUT_ADDRESS, OUTPUT_ADDRESS = (LOAD, 25), (LOAD, 34), (STORE, 12)
LINES = 2048  # On-chip buffer lines, shared by weights and inputs.
BUFFER = 512 << 10  # Largest weight matrix that fits.


def header(position, opcode, body):
    return 0xA5 << 24 | position << 12 | opcode << 7 | len(body)


def scale_fields(scale):
    """Split a weight scale into the Q31 multiplier and the exponent field."""
    shift = 0
    while scale < 0.5:
        scale, shift = scale * 2, shift + 1
    mantissa = struct.unpack("<f", struct.pack("<f", scale))[0]
    return int(mantissa * 2**31), 0x40000EC + 8 * (4 - shift)


def dense(cols, rows, batch=1, bits=4, scale=0.05):
    """FP16 [batch, cols] times a [rows, cols] matrix, FP16 result."""
    size = rows * cols * bits // 8
    if batch not in (1, 2, 8) or cols % 64 or rows % 32 or rows < 128 or size > BUFFER:
        raise ValueError("Unsupported shape")
    high = 2 if batch > 1 else 1
    wide = batch // high
    held = -(-size // 2048) * 2048
    # Weights and inputs are both double-buffered when two copies of each fit.
    twice = held // 256 + cols // 4 <= LINES
    lines = held // (256 if twice else 512)
    banks = held // (512 if twice else 1024)
    resident = banks << 20 if twice else 0
    pitch = -(-cols * batch // 128) * 128 // high
    integer = bits < 16
    multiplier, exponent = scale_fields(scale) if integer else (0, 0x4000000)
    full = 0xFFFFFFFF
    limit = [0x3FFFFF] * 4

    cfg = [
        1,
        0x3C002000,
        1,
        64,
        1,
        high,
        wide,
        rows,
        0,
        0,
        0,
        high << 16,
        rows << 16 | wide,
        0,
        0,
        0,
        0x908061F,
    ]
    load = [0] * 43
    load[0], load[3] = 1, 0x424 if integer else 0x24
    load[5], load[6] = cols, 0x1100000 | cols
    load[8] = (
        0x2080000 | (0xA00 if twice else 0x200) | {4: 0x44, 8: 0x04, 16: 0x114}[bits]
    )
    load[9] = (0x800 + banks + cols // 16) << 16 | lines
    load[16], load[18:22] = 0x7FF, limit
    load[24] = resident | 5
    load[26] = load[27] = size // 512
    load[28], load[29], load[30], load[33] = 4, rows, 0x10000, 2
    load[36], load[37], load[38] = pitch * high // 16, pitch, cols
    load[39] = load[40] = full
    conv = [0] * 32
    conv[0], conv[1] = 1, 0x4101 if integer else 0x4001
    conv[2] = {4: 0x144, 8: 0x104, 16: 0x194}[bits]
    conv[3] = (lines + cols // 8) << 12 | lines
    conv[4], conv[5], conv[6], conv[7] = 0x47040, resident | 0x11, rows, 0x421
    conv[8] = conv[9] = cols
    conv[10], conv[13], conv[15] = 0x2300000, {4: 0x387, 8: 7, 16: 0}[bits], 0x57C
    conv[17], conv[18] = exponent, 0x1C000014 if integer else 4
    conv[20] = multiplier
    conv[24:27] = 0x9001, 0x87F00, 0x100004
    conv[31] = 9 if integer else 0
    store = [0] * 33
    store[0], store[2], store[3] = 0x180001, 0x24, rows * batch
    store[8], store[9], store[10] = rows * batch // 16, rows * wide, rows
    store[11] = 0x7C00
    store[13:16] = [full] * 3
    store[16:20] = 0x1001, 0x87F00, 0x100004, 0x7FF
    store[20:24] = limit
    store[27:32] = 2, wide, rows, high << 16 | 1, rows << 16 | wide
    return [
        word
        for i, (op, body) in enumerate(
            ((CFG, cfg), (LOAD, load), (CONV, conv), (STORE, store))
        )
        for word in (header(i, op, body), *body)
    ]


def commands(words):
    """Yield (byte offset, opcode, body), skipping padding between tiles."""
    i = 0
    while i < len(words):
        if words[i] >> 24 != 0xA5:
            i += 1
            continue
        n = words[i] & 0x7F
        yield i * 4, words[i] >> 7 & 31, list(words[i + 1 : i + 1 + n])
        i += 1 + n


def mismatches(ours, theirs):
    """Differing words, ignoring address fields that hold no meaning until load."""
    a, b = list(commands(ours)), list(commands(theirs))
    if [(o, p) for o, p, _ in a] != [(o, p) for o, p, _ in b]:
        return ["layout"]
    return [
        f"{NAMES.get(op, op)}[{i}] {x:x}!={y:x}"
        for (_, op, p), (_, _, q) in zip(a, b)
        for i, (x, y) in enumerate(zip(p, q))
        if x != y and (op, i) not in (WEIGHT_ADDRESS, INPUT_ADDRESS, OUTPUT_ADDRESS)
    ]
