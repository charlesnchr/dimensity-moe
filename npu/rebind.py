"""Give MediaTek's constant-weight kernels weights that arrive at run time.

For INT4 weights supplied as inputs, the compiler emits a program that returns
wrong results. The constant-weight program for the same graph is correct and
has the same layout and relocation offsets. Copying its weight-source fields
into the run-time program yields one small program that serves any expert.

Everything else stays as compiled for the run-time container. In particular its
scratch buffers may be reused where the constant program's are not, so its
signal and wait flags must survive.
"""

import struct

from mdla import ACTIVATION, BIAS, CONV, LOAD, STORE, commands
from probe import code

# Weight source: load mode, tile strides, tile height, and the matching CONV flag.
SOURCE = {(LOAD, 3), (LOAD, 26), (LOAD, 27), (LOAD, 28), (CONV, 1)}
# Unset address words that the driver fills in from the relocation table.
ADDRESS = {(LOAD, 25), (LOAD, 34), (STORE, 12), (BIAS, 8), (3, 18), (ACTIVATION, 12)}
# Longer forms of two commands have an address elsewhere: a LOAD for a product of two computed values, and a
# BIAS that also reads a constant. The third number is the command's length.
LONGER = {(LOAD, 36, 45), (BIAS, 6, 14), (BIAS, 6, 16)}
# A signal in one tile's STORE and the matching wait in a later LOAD.
ORDER = {(LOAD, 1), (STORE, 0)}


def layout(program):
    return [(o, op, len(p)) for o, op, p in program]


def rebind(runtime, constant):
    """Repair every matrix program in `runtime`.

    The compiler does not store programs in a fixed order, so each takes its fields from a constant
    program with the same layout. A constant network with fewer layers can serve a deeper one.
    """
    donors = [list(commands(words)) for _, words in code(constant) if words]
    out = bytearray(runtime)
    for at, words in code(runtime):
        ours = list(commands(words))
        if not ours:
            continue
        if not source(ours):
            continue  # It reads no weights, so there is nothing to repair.
        same = [d for d in donors if layout(d) == layout(ours)]
        if not same:
            raise ValueError("The two programs do not share a command layout")
        # Several programs may share a layout and still compute different things.
        apart = [differences(ours, d) for d in same]
        same = [d for d, other in zip(same, apart) if not other]
        if not same:
            raise ValueError(
                f"The two programs compute different graphs: {sorted(min(apart, key=len))}"
            )
        if len({tuple(source(d)) for d in same}) > 1:
            raise ValueError("Constant programs with one layout disagree")
        for offset, i, value in source(same[0]):
            struct.pack_into("<I", out, at + offset + 4 + 4 * i, value)
    return bytes(out)


def differences(ours, donor):
    """Fields that differ although neither the weights' source nor the memory layout explains it."""
    other = {
        (op, i)
        for (_, op, p), (_, _, q) in zip(ours, donor)
        for i, (x, y) in enumerate(zip(p, q))
        if x != y and (op, i, len(p)) not in LONGER
    }
    return other - SOURCE - ADDRESS - ORDER


def source(program):
    """List (command offset, word, value) for every weight-source field."""
    return [
        (offset, i, value)
        for offset, op, body in program
        for i, value in enumerate(body)
        if (op, i) in SOURCE
    ]
