"""A Qwen4 routed expert as one NPU program whose weights arrive at run time."""

import numpy as np
from neuron import (
    FULLY_CONNECTED,
    LOGISTIC,
    MUL,
    T_FLOAT32,
    T_QUANT4_SYMM,
    Model,
    library,
)

T_QUANT8_SYMM = 13
HIDDEN, INNER = 2048, 512


def expert(
    batch=8, bits=4, weights=None, scales=(0.05, 0.05, 0.05), fused=1, native=False
):
    """Build `fused` experts side by side. Without `weights`, they become inputs."""
    m = Model(library())
    kind = {4: T_QUANT4_SYMM, 8: T_QUANT8_SYMM, 16: T_FLOAT32}[bits]
    inputs, outputs = [], []

    def dense(x, rows, cols, which, data):
        w = m.operand(
            kind, (rows, cols), data, scale=0 if bits == 16 else scales[which]
        )
        if data is None:
            inputs.append(w)
        b = m.operand(T_FLOAT32, (rows,), np.zeros(rows, np.float32))
        y = m.operand(T_FLOAT32, (batch, rows))
        m.op(FULLY_CONNECTED, [x, w, b, m.scalar(0)], [y])
        return y

    def pair(code, a, b=None, width=INNER):
        y = m.operand(T_FLOAT32, (batch, width))
        m.op(code, [a] if b is None else [a, b, m.scalar(0)], [y])
        return y

    for e in range(fused):
        x = m.operand(T_FLOAT32, (batch, HIDDEN))
        inputs.append(x)
        g, u, d = weights[e] if weights else (None, None, None)
        gate = dense(x, INNER, HIDDEN, 0, g)
        up = dense(x, INNER, HIDDEN, 1, u)
        hidden = pair(MUL, pair(MUL, gate, pair(LOGISTIC, gate)), up)
        outputs.append(dense(hidden, HIDDEN, INNER, 2, d))
    m.finish(inputs, outputs, native=native)
    return m


UNIT = 1 / 64  # Scale baked into the instructions. Real scales arrive per row.


def scaled_expert(batch=2, weights=None):
    """One expert whose INT4 weights and per-row FP16 scales are run-time inputs.

    Input order is x, then (weights, scales) for gate, up and down. Scales are
    divided by UNIT. With `weights`, only x and the scales remain as inputs.
    """
    m = Model(library())
    inputs = [m.operand(T_FLOAT32, (batch, HIDDEN))]

    def dense(x, rows, cols, data):
        w = m.operand(T_QUANT4_SYMM, (rows, cols), data, scale=UNIT)
        if data is None:
            inputs.append(w)
        b = m.operand(T_FLOAT32, (rows,), np.zeros(rows, np.float32))
        y, z = (m.operand(T_FLOAT32, (batch, rows)) for _ in range(2))
        m.op(FULLY_CONNECTED, [x, w, b, m.scalar(0)], [y])
        s = m.operand(T_FLOAT32, (1, rows))
        inputs.append(s)
        m.op(MUL, [y, s, m.scalar(0)], [z])
        return z

    def multiply(a, b):
        y = m.operand(T_FLOAT32, (batch, INNER))
        m.op(MUL, [a, b, m.scalar(0)], [y])
        return y

    g, u, d = weights or (None, None, None)
    gate, up = dense(inputs[0], INNER, HIDDEN, g), dense(inputs[0], INNER, HIDDEN, u)
    sigmoid = m.operand(T_FLOAT32, (batch, INNER))
    m.op(LOGISTIC, [gate], [sigmoid])
    y = dense(multiply(multiply(gate, sigmoid), up), HIDDEN, INNER, d)
    m.finish(inputs, [y], native=True)
    return m
