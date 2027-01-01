"""Check the MDLA assembler, weight packer and rebinding against MediaTek's compiler."""

import ctypes
import itertools
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "npu"))

import attention
import chain
import converse
import dla
import draft
import full
import huffman
import join
import kernel
import layer
import mdla
import misses
import prompt
import spread
import steps
import whole
from expert import T_QUANT8_SYMM, expert
from neuron import FULLY_CONNECTED, T_FLOAT32, T_INT32, T_QUANT4_SYMM, Model, library
from pack import pack4
from probe import build, code
from rebind import ORDER, SOURCE, rebind
from selection import KERNELS, SHAPES, unpack4

RESHAPE, BATCH_MATMUL, BOOL = 22, 102, 6


def compiled(cols, rows, batch, bits, scale, seed=0):
    random = np.random.default_rng(seed)
    kind = {4: T_QUANT4_SYMM, 8: T_QUANT8_SYMM, 16: T_FLOAT32}[bits]
    if bits == 16:
        weights, scale = random.standard_normal((rows, cols)).astype(np.float32), 0
    else:
        weights = random.integers(-7, 8, (rows, cols)).astype(np.int8)
    m = Model(library())
    x = m.operand(T_FLOAT32, (batch, cols))
    w = m.operand(kind, (rows, cols), weights, scale=scale)
    b = m.operand(T_FLOAT32, (rows,), np.zeros(rows, np.float32))
    y = m.operand(T_FLOAT32, (batch, rows))
    m.op(FULLY_CONNECTED, [x, w, b, m.scalar(0)], [y])
    m.finish([x], [y], native=True)
    return build(m), weights


class Assembler(unittest.TestCase):
    def test_matches_compiler_on_random_layers(self):
        random = np.random.default_rng(5)
        tried = 0
        while tried < 60:
            cols, rows = (
                64 * int(random.integers(1, 41)),
                32 * int(random.integers(4, 65)),
            )
            batch, bits = int(random.choice([1, 2, 8])), int(random.choice([4, 8, 16]))
            if rows * cols * bits // 8 > mdla.BUFFER:
                continue
            tried += 1
            scale = float(np.float32(random.uniform(0.002, 0.45)))
            with self.subTest(
                cols=cols, rows=rows, batch=batch, bits=bits, scale=scale
            ):
                blob, _ = compiled(cols, rows, batch, bits, scale)
                ours = mdla.dense(cols, rows, batch, bits, scale)
                self.assertEqual(mdla.mismatches(ours, code(blob)[0][1]), [])

    def test_mismatch_is_reported(self):
        words = mdla.dense(256, 256)
        changed = list(words)
        changed[8] ^= 1
        self.assertEqual(len(mdla.mismatches(changed, words)), 1)

    def test_rejects_unsupported_shapes(self):
        for args in ((60, 256), (64, 32), (2048, 2048, 1, 16), (256, 256, 3)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                mdla.dense(*args)


class Packing(unittest.TestCase):
    def test_equals_compiler_bytes(self):
        for cols, rows in ((2048, 512), (512, 2048), (256, 128)):
            with self.subTest(cols=cols, rows=rows):
                blob, weights = compiled(cols, rows, 1, 4, 0.05, seed=cols)
                self.assertIn(pack4(weights), blob)

    def test_unpacking_reverses_it(self):
        random = np.random.default_rng(4)
        for shape in SHAPES:
            weights = random.integers(-8, 8, shape).astype(np.int8)
            np.testing.assert_array_equal(unpack4(pack4(weights), *shape), weights)

    def test_rejects_partial_tiles(self):
        with self.assertRaises(ValueError):
            pack4(np.zeros((512, 100), np.int8))


class Rebinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        random = np.random.default_rng(
            1
        )  # Uniform weights compile to a constant instead.
        shapes = (512, 2048), (512, 2048), (2048, 512)
        weights = [random.integers(-7, 8, s).astype(np.int8) for s in shapes]
        cls.runtime = build(expert(batch=2, native=True))
        cls.constant = build(expert(batch=2, native=True, weights=[weights]))

    def test_changes_only_the_weight_source(self):
        out = rebind(self.runtime, self.constant)
        self.assertEqual(len(out), len(self.runtime))
        (at, words), *_ = code(self.runtime)
        end = at + 4 * len(words)
        self.assertEqual(out[:at] + out[end:], self.runtime[:at] + self.runtime[end:])
        before, after, wanted = (
            list(mdla.commands(code(b)[0][1]))
            for b in (self.runtime, out, self.constant)
        )
        changed = 0
        for (_, op, p), (_, _, q), (_, _, r) in zip(before, after, wanted):
            for i, (x, y, z) in enumerate(zip(p, q, r)):
                if (op, i) in SOURCE:
                    self.assertEqual(y, z)
                    changed += x != y
                else:
                    self.assertEqual(y, x)
        self.assertEqual(changed, 3 * len(SOURCE))

    def test_keeps_synchronisation_of_shared_scratch_memory(self):
        random = np.random.default_rng(2)
        shapes = (512, 2048), (512, 2048), (2048, 512)
        weights = [
            [random.integers(-7, 8, s).astype(np.int8) for s in shapes]
            for _ in range(6)
        ]
        runtime = build(expert(batch=2, fused=6, native=True))
        out = rebind(
            runtime, build(expert(batch=2, fused=6, native=True, weights=weights))
        )
        flags = [
            [
                p[i]
                for _, op, p in mdla.commands(code(b)[0][1])
                for o, i in ORDER
                if o == op
            ]
            for b in (runtime, out)
        ]
        self.assertEqual(*flags)

    def test_rejects_a_different_program(self):
        with self.assertRaises(ValueError):
            rebind(self.runtime, build(expert(batch=8, native=True)))

    def test_one_short_donor_repairs_every_program(self):
        """A network holding the program twice needs the same edits in both places."""
        (at, words), *_ = code(self.runtime)
        block = self.runtime[at - 8 : at + 4 * len(words)]
        out = rebind(self.runtime + block, self.constant)
        once = rebind(self.runtime, self.constant)
        self.assertEqual(out[: len(once)], once)
        self.assertEqual(out[len(once) :], once[at - 8 : at + 4 * len(words)])


def product(weights=None):
    """A matrix whose result is multiplied with a stored state, as in DeltaNet."""
    m = Model(library())
    x, state = m.operand(T_FLOAT32, (1, 2048)), m.operand(T_FLOAT32, (16, 256, 128))
    w = m.operand(T_QUANT4_SYMM, (2048, 2048), weights, scale=0.05)
    bias, y = (
        m.operand(T_FLOAT32, (2048,), np.zeros(2048, np.float32)),
        m.operand(T_FLOAT32, (1, 2048)),
    )
    m.op(FULLY_CONNECTED, [x, w, bias, m.scalar(0)], [y])
    keys, out = m.operand(T_FLOAT32, (16, 1, 128)), m.operand(T_FLOAT32, (16, 1, 256))
    m.op(
        RESHAPE, [y, m.operand(T_INT32, (3,), np.array([16, 1, 128], np.int32))], [keys]
    )
    off, on = (m.operand(BOOL, (), np.array([v], np.int8)) for v in (0, 1))
    m.op(BATCH_MATMUL, [keys, state, off, on], [out])
    m.finish([x, state] + ([w] if weights is None else []), [out], native=True)
    return build(m)


class LongerCommands(unittest.TestCase):
    """An address may sit where an ordinary load keeps a stride. Only the command's length tells them apart."""

    @classmethod
    def setUpClass(cls):
        cls.runtime = product()
        cls.constant = product(
            np.random.default_rng(0).integers(-7, 8, (2048, 2048)).astype(np.int8)
        )

    def spoil(self, length):
        """Change word 36 of the load with this many words."""
        (at, words), *_ = code(self.runtime)
        offset = next(
            o
            for o, op, p in mdla.commands(words)
            if op == mdla.LOAD and len(p) == length
        )
        out = bytearray(self.runtime)
        out[at + offset + 4 + 4 * 36] ^= 1
        return bytes(out)

    def test_accepts_an_address(self):
        self.assertEqual(len(rebind(self.runtime, self.constant)), len(self.runtime))
        self.assertEqual(len(rebind(self.spoil(45), self.constant)), len(self.runtime))

    def test_still_rejects_a_stride(self):
        with self.assertRaises(ValueError):
            rebind(self.spoil(43), self.constant)


class Sending(unittest.TestCase):
    def test_only_empty_pages_are_left_out(self):
        rng, page = np.random.default_rng(4), converse.PAGE
        for _ in range(50):
            data = np.zeros(int(rng.integers(1, 300)) * page, np.uint8)
            for _ in range(int(rng.integers(0, 5))):
                at = int(rng.integers(0, len(data) // page)) * page
                part = data[at : at + int(rng.integers(1, 90)) * page]
                part[:] = rng.integers(0, 256, len(part))
            data = data[: len(data) - int(rng.integers(0, page))]
            there, end = np.zeros_like(data), 0
            for first, last in converse.filled(data.tobytes()):
                self.assertEqual(first % page, 0)
                self.assertGreater(first, end - 1)
                there[first:last], end = data[first:last], last
            np.testing.assert_array_equal(there, data)
        self.assertEqual(converse.filled(bytes(3 * page)), [])
        self.assertEqual(converse.filled(bytes(99 * page) + b"x"), [(99 * page, 99 * page + 1)])

    def test_a_cable_needs_no_wifi(self):
        for serial, cable in (("3B1F0A", True), ("192.0.2.7:5555", False), ("adb-3B1F0A._adb-tls-connect._tcp", False), ("unknown", False)):
            with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, serial + "\n", "")):
                self.assertEqual(converse.by_cable(), cable, serial)


class Chain(unittest.TestCase):
    """Feed chain.check results made from exact arithmetic, then spoil them."""

    DEPTH = 2

    def results(self, spoil=None):
        x, picks = chain.noise(1000, chain.HIDDEN, 600), []
        for index in range(self.DEPTH):
            _, pick, _ = chain.layer(x, index)
            if spoil == index:
                pick = np.append(pick[:-1], next(e for e in range(48) if e not in pick))
            x, _, _ = chain.layer(x, index, pick)
            picks.append(pick)
        raw = np.array([1, self.DEPTH], "<u4").tobytes()
        return raw + x.astype("<f2").tobytes() + np.array(picks, "<i4").tobytes()

    def checked(self, raw):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "out"
            path.write_bytes(raw)
            return chain.check(path)

    def test_accepts_exact_results(self):
        same, ties, wrong, errors = self.checked(self.results())
        self.assertEqual((same, ties, wrong), (2, 0, 0))
        self.assertLess(max(errors), 0.001)

    def test_reports_a_wrong_choice(self):
        self.assertEqual(self.checked(self.results(spoil=1))[:3], (1, 0, 1))

    def test_reports_wrong_values(self):
        raw = bytearray(self.results())
        raw[8 : 8 + 2 * chain.HIDDEN] = bytes(2 * chain.HIDDEN)
        self.assertGreater(max(self.checked(bytes(raw))[3]), 0.9)

    def test_rejects_an_impossible_choice(self):
        raw = bytearray(self.results())
        raw[-4:] = (48).to_bytes(4, "little")
        with self.assertRaises(ValueError):
            self.checked(bytes(raw))


def tiny_kernel(room=64, signature=kernel.SIGNATURE):
    """A made-up RISC-V file with the sections and symbols that kernel.py reads."""
    names = b"\0.text\0.mvpu.kernel.info\0.symtab\0.strtab\0"
    strings = b"\0_start\0kernel_entry\0"
    symbols = struct.pack("<IIIBBH", 1, 0, 16, 2, 0, 1)
    symbols += struct.pack("<IIIBBH", 8, 16, room, 2, 0, 1)
    parts = [
        b"",
        b"\xaa" * (16 + room + 16),
        signature.encode(),
        symbols,
        strings,
        names,
    ]
    labels = [b"", b".text", b".mvpu.kernel.info", b".symtab", b".strtab", b""]
    at, rows, body = 52, [], b""
    for label, part in zip(labels, parts):
        name = names.index(b"\0" + label + b"\0") + 1 if label else 0
        rows.append(
            struct.pack("<10I", name, 1, 0, 0, at + len(body), len(part), 0, 0, 1, 0)
        )
        body += part
    head = b"\x7fELF\x01\x01\x01".ljust(16, b"\0")
    head += struct.pack(
        "<HHIIIIIHHHHHH", 2, 243, 1, 0, 0, at + len(body), 0, 52, 0, 0, 40, 6, 5
    )
    return head + body + b"".join(rows)


class Misses(unittest.TestCase):
    def random_use(self, seed=3, passes=60):
        random = np.random.default_rng(seed)
        odds = random.dirichlet(np.full(misses.EXPERTS, 0.2))
        uses = [
            np.unique(random.choice(256, 12, p=odds)).tolist() for _ in range(passes)
        ]
        return uses, np.arange(256, 0, -1).astype(float)

    def test_counts_by_hand(self):
        start = np.zeros(misses.EXPERTS)
        start[[1, 2]] = 2, 1
        uses = [[1, 3], [1, 3], [2]]
        self.assertEqual(misses.replay(uses, start, 2, "fixed"), [1, 1, 0])
        # 3 replaces 2 and stays. 2 is then missing.
        self.assertEqual(misses.replay(uses, start, 2, "recent"), [1, 0, 1])

    def test_perfect_never_loses_and_more_room_never_hurts_it(self):
        uses, start = self.random_use()
        best = [
            sum(misses.replay(uses, start, n, "perfect")) for n in (16, 32, 64, 256)
        ]
        self.assertEqual(best, sorted(best, reverse=True))
        self.assertEqual(best[-1], 0)
        for size, least in zip((16, 32, 64), best):
            for policy in ("recent", "fixed"):
                self.assertGreaterEqual(
                    sum(misses.replay(uses, start, size, policy)), least
                )

    def test_reads_records_with_six_or_eight_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = b""
            for index in range(40):
                raw += struct.pack("<4i", 9, index, 2, 0) + bytes(
                    [*range(6), *range(3, 9)]
                )
            for index in range(40):
                raw += struct.pack("<4i", 11, index, 1, 8 << 8) + bytes(range(8))
            path = Path(tmp) / "r.bin"
            path.write_bytes(raw)
            path.with_suffix(".json").write_text(
                f'[{{"chat": "a", "start": 0, "end": {len(raw)}}}]'
            )
            chats = misses.load([path])
        prompt, reply = chats["a"]
        self.assertEqual(
            (prompt[0], prompt[1], prompt[2][0]), (False, 2, list(range(9)))
        )
        self.assertEqual((reply[0], reply[1], reply[2][39]), (True, 1, list(range(8))))

    def test_rejects_a_missing_layer(self):
        with self.assertRaises(ValueError):
            misses.check({"a": [(True, 1, [list(range(6))] * 39)]})


class Reference(unittest.TestCase):
    def test_deltanet_matches_plain_loops(self):
        random = np.random.default_rng(2)
        store = {}

        def weight(name):
            key = name.split(".")[-1]
            size = layer.SHAPES.get(key) or {"norm": (128,)}.get(key, (32,))
            if name not in store:
                store[name] = random.standard_normal(size) / 8
            return store[name]

        x = random.standard_normal(2048)
        state, history = (
            random.standard_normal((32, 128, 128)) / 9,
            random.standard_normal((8192, 3)),
        )
        out, after, moved = layer.deltanet(x, state, history, weight)
        flat, kernel = (
            weight("linear_attn.in_proj_qkv") @ x,
            weight("linear_attn.conv1d"),
        )
        lined = np.concatenate([history, flat[:, None]], 1)
        mixed = np.array([np.dot(kernel[c], lined[c]) for c in range(8192)])
        mixed = mixed / (1 + np.exp(-mixed))
        decay = np.log(
            1
            + np.exp(
                weight("linear_attn.in_proj_a") @ x + weight("linear_attn.dt_bias")
            )
        )
        beta, ys = 1 / (1 + np.exp(-(weight("linear_attn.in_proj_b") @ x))), []
        for h in range(32):
            q, k = (mixed[at + h // 2 * 128 :][:128] for at in (0, 2048))
            q, k = (a / np.sqrt(a @ a + 1e-6) for a in (q, k))
            v, own = (
                mixed[4096 + h * 128 :][:128],
                state[h] * np.exp(-np.exp(weight("linear_attn.A_log")[h]) * decay[h]),
            )
            own = own + beta[h] * np.outer(v - own @ k, k)
            np.testing.assert_allclose(after[h], own, rtol=1e-9, atol=1e-12)
            y = own @ q / np.sqrt(128)
            ys.append(y / np.sqrt((y * y).mean() + 1e-6) * weight("linear_attn.norm"))
        gate = 1 / (1 + np.exp(-(weight("linear_attn.in_proj_z") @ x)))
        np.testing.assert_allclose(
            out, weight("linear_attn.out_proj") @ (np.concatenate(ys) * gate), rtol=1e-8
        )
        np.testing.assert_array_equal(moved, lined[:, 1:])


class Kernels(unittest.TestCase):
    def test_reads_the_entry_and_signature(self):
        d = tiny_kernel()
        found, size = kernel.sections(d)
        self.assertEqual(size, len(d))
        self.assertEqual(kernel.functions(d, found)["kernel_entry"], (16, 64))
        at, n = found[".mvpu.kernel.info"]
        self.assertEqual(d[at : at + n].decode(), kernel.SIGNATURE)

    def test_replaces_only_the_entry(self):
        before = tiny_kernel()
        with (
            mock.patch.object(kernel, "host", return_value=before),
            mock.patch.object(kernel, "compile_c", return_value=b"\x82\x80"),
        ):
            after = kernel.build("clang", "mix")
        first = kernel.sections(before)[0][".text"][0] + 16
        self.assertEqual(
            after[:first] + after[first + 64 :], before[:first] + before[first + 64 :]
        )
        self.assertEqual(after[first : first + 64], b"\x82\x80".ljust(64, b"\0"))

    def test_rejects_code_that_does_not_fit(self):
        with (
            mock.patch.object(kernel, "host", return_value=tiny_kernel(room=8)),
            mock.patch.object(kernel, "compile_c", return_value=bytes(10)),
            self.assertRaises(ValueError),
        ):
            kernel.build("clang", "mix")

    def test_entry_is_the_function_alone(self):
        d = tiny_kernel()
        first = kernel.sections(d)[0][".text"][0] + 16
        with mock.patch.object(kernel, "host", return_value=d):
            self.assertEqual(kernel.entry(), d[first : first + 64])

    def test_rejects_other_processors(self):
        d = bytearray(tiny_kernel())
        struct.pack_into("<H", d, 18, 183)
        with self.assertRaises(ValueError):
            kernel.sections(bytes(d))


@unittest.skipUnless("NDK" in os.environ, "Set NDK to compile kernels")
class VectorCode(unittest.TestCase):
    """Compile kernel.c and check the words that reach the vector unit."""

    def compiled(self, name):
        tools = Path(os.environ["NDK"]) / "toolchains/llvm/prebuilt/linux-x86_64/bin"
        with tempfile.TemporaryDirectory() as work:
            return kernel.compile_c(tools / "clang", name, work=work)

    def test_every_kernel_stands_alone_and_fits(self):
        for name, room in (
            *((name, 2236) for name in KERNELS),
            ("graft", 1034),
        ):
            with self.subTest(name=name):
                self.assertLessEqual(len(self.compiled(name)), room)

    def test_lanes_uses_the_decoded_words(self):
        code = self.compiled("lanes")
        for header, word in (
            (0x011F, 0x07610000 | 1000),  # v_mov.us v1 , 1000
            (0x041F, 0x96400040 | 4 << 7 | 2),  # v_load_1d.inc.us v0 , u2 , u4
            (0x011F, 0x1E020000 | 1 << 8 | 0),  # v_add.us v2 , v0 , v1
            (0x101F, 0x2E440040 | 4 << 7 | 3),  # v_store_1d.inc.us v2 , u3 , u4
        ):
            with self.subTest(word=hex(word)):
                self.assertIn(struct.pack("<HI", header, word), code)

    def test_graft_has_twelve_places_for_indices(self):
        code = self.compiled("graft")
        words = [
            struct.unpack_from("<I", code, i)[0] for i in range(0, len(code) - 3, 2)
        ]
        marked = [w for w in words if w >> 12 == 0x7AB1E and w & 127 == 0x37]
        self.assertEqual(len(marked), 12)


class Container(unittest.TestCase):
    def test_vector_and_truncation(self):
        body = (2).to_bytes(8, "little") + b"\4\0\0\0abcd" + b"\4\0\0\0efgh"
        self.assertEqual(dla.parse(body, 0, len(body))[0], "vec")
        self.assertIsNone(dla.fields(body, 8, len(body) - 1))

    def test_buffer_needs_a_complete_size_word(self):
        # One map entry with buffer id 42 and an empty payload.
        for length in range(9):
            data = struct.pack("<QIQI", 1, 8, 42, length) + bytes(length)
            with self.subTest(length=length):
                expected = [{42: (len(data), 0)}] if length == 8 else []
                self.assertEqual(dla.payloads(data), expected)


class Huffman(unittest.TestCase):
    """The format for weights below 4 bits, against MediaTek's compiler and against itself."""

    def compiled(self, q):
        """The compiler's own encoding of a matrix: the whole network and its LOAD command."""
        m = Model(library())
        rows, cols = q.shape
        x = m.operand(T_FLOAT32, (1, cols))
        w = m.operand(T_QUANT4_SYMM, q.shape, q, scale=0.05)
        b = m.operand(T_FLOAT32, (rows,), np.zeros(rows, np.float32))
        y = m.operand(T_FLOAT32, (1, rows))
        m.op(FULLY_CONNECTED, [x, w, b, m.scalar(0)], [y])
        m.finish([x], [y], native=True)
        blob = build(m, "--mdla3-wt-pruned")
        ((_, words),) = code(blob)
        (load,) = [p for _, op, p in mdla.commands(words) if op == mdla.LOAD]
        return blob, load

    def test_same_bytes_as_the_compiler(self):
        normal = np.random.default_rng(3).normal(size=(512, 2048))
        for spread, top, shape in (
            (1.2, 1, (512, 2048)),
            (0.7, 3, (512, 2048)),
            (0.7, 3, (2048, 512)),
        ):
            q = np.clip(np.round(normal.reshape(shape) / spread), -top, top).astype(
                np.int8
            )
            blob, load = self.compiled(q)
            sizes = [(load[43] >> 4 * i & 15) + 1 for i in range(2 * top + 1)]
            raw = b"".join(int(v).to_bytes(4, "little") for v in load[45:49])[
                : len(sizes)
            ]
            values = [(v & 15) - 16 * ((v & 15) > 7) for v in raw]
            data, starts = huffman.encode(q, values, sizes)
            self.assertIn(data, blob)
            self.assertEqual(starts, [(load[i] - load[34]) * 32 for i in range(34, 43)])
            self.assertEqual(huffman.table(values, sizes), list(load[43:49]))
            count = [(q == v).sum() for v in values]
            self.assertEqual(sorted(huffman.lengths(count)), sizes)

    def test_decode_returns_the_matrix(self):
        weights = np.random.default_rng(4).normal(size=(64, 128))
        q, scale, count = huffman.fit(weights, 1.05, 0.1)
        book = huffman.book(count)
        data, starts = huffman.encode(q, *book)
        np.testing.assert_array_equal(huffman.decode(data, starts, q.shape, *book), q)
        self.assertLess(huffman.cost(count), 2.3)
        self.assertLess(
            np.linalg.norm(q * scale - weights) / np.linalg.norm(weights), 0.32
        )

    def test_flat_code_has_one_size(self):
        draw = np.random.default_rng(5)
        size = {
            len(
                huffman.encode(
                    draw.choice([-3, -1, 1, 3], (512, 2048), p=p),
                    [-3, -1, 1, 3],
                    [2] * 4,
                )[0]
            )
            for p in ((0.25,) * 4, (0.7, 0.1, 0.1, 0.1))
        }
        self.assertEqual(size, {272384})  # 2.08 bits a weight.

    def test_lengths_are_optimal_and_limited(self):
        self.assertEqual(huffman.lengths([8, 4, 2, 1, 1]).tolist(), [1, 2, 3, 4, 4])
        steep = huffman.lengths([4.0**-i for i in range(12)])
        self.assertEqual(steep.max(), 8)
        self.assertEqual(sum(2.0**-n for n in steep), 1)

    def test_escapes_keep_outliers(self):
        weights = np.random.default_rng(6).normal(size=(64, 256))
        weights[3, 7] = 40
        q, s, _ = huffman.fit(weights, 0.65, 0)
        without = np.linalg.norm((q * s - weights)[3])
        q, s, count = huffman.fit(weights, 0.65, 0, top=7, escape=8)
        self.assertAlmostEqual((q * s)[3, 7], 40, delta=2)
        self.assertLess(np.linalg.norm((q * s - weights)[3]), without / 3)
        self.assertGreater(count[-1], 0)

    def test_a_value_without_a_code_is_refused(self):
        with self.assertRaises(ValueError):
            huffman.encode(np.full((16, 64), 5), [0, 1], [1, 1])
        with self.assertRaises(ValueError):
            huffman.canonical([1, 2])


class Attention(unittest.TestCase):
    """The reference for the attention layers, with small random weights in place of the real ones."""

    def setUp(self):
        random = np.random.default_rng(3)
        wide, pair, rows = attention.WIDE, attention.PAIR, attention.ROWS
        self.x = random.standard_normal((9, 40))
        self.into = random.standard_normal(((rows + pair + attention.HEADS) * wide, 40))
        self.out = random.standard_normal((30, attention.HEADS * wide)) / 64
        self.gain = {n: random.standard_normal(wide) / 4 for n in "qk"}
        for name, value in (
            ("matrix", lambda n, _: self.into if n == "attention.in" else self.out),
            ("bias", lambda _: 0),
            ("weight", lambda n, _: self.gain[n.split(".")[1][0]]),
        ):
            patch = mock.patch.object(attention, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def one_by_one(self):
        """The same as the engine writes it: every token, head and earlier token on its own."""
        wide, each = attention.WIDE, attention.EACH
        angle = attention.THETA ** (-np.arange(32) / 32)

        def turn(v, at):
            c, s, new = np.cos(at * angle), np.sin(at * angle), v.copy()
            new[:32] = v[:32] * c - v[32:64] * s
            new[32:64] = v[:32] * s + v[32:64] * c
            return new

        def normal(v, n):
            return v / np.sqrt((v * v).mean() + 1e-6) * (1 + self.gain[n])

        flat, rows = [(self.into @ x).reshape(-1, wide) for x in self.x], []
        for t, now in enumerate(flat):
            read = []
            for head in range(attention.HEADS):
                group, place = divmod(head, each)
                q = turn(normal(now[group * (each + 1) + place], "q"), t)
                score, values = [], []
                for u, old in enumerate(flat[: t + 1]):
                    k = turn(normal(old[group * (each + 1) + each], "k"), u)
                    score.append(q @ k / 16)
                    values.append(old[attention.ROWS + group])
                share = np.exp(score) / np.exp(score).sum()
                gate = now[attention.ROWS + attention.PAIR + head]
                read.append(share @ np.array(values) / (1 + np.exp(-gate)))
            rows.append(self.out @ np.concatenate(read))
        return np.array(rows)

    def test_many_tokens_at_once_equal_one_by_one(self):
        got = attention.attend(self.x)[0]
        np.testing.assert_allclose(got, self.one_by_one(), rtol=1e-9)

    def test_a_width_that_the_npu_reads_wrongly_is_refused(self):
        with self.assertRaisesRegex(ValueError, "multiple of 8"):
            attention.network("attention", 3, 1021)

    def test_later_tokens_change_nothing(self):
        got = attention.attend(self.x)[0][:5]
        np.testing.assert_allclose(got, attention.attend(self.x[:5])[0], rtol=1e-9)

    def test_factors_for_the_phone_rotate_like_the_reference(self):
        x = np.random.default_rng(4).standard_normal((700, attention.WIDE))
        want = attention.rotate(x)[-3:]
        cosine, sine = attention.factors(697, 3)
        partner = np.zeros_like(x[-3:])
        partner[:, :32], partner[:, 32:64] = -x[-3:, 32:64], x[-3:, :32]
        np.testing.assert_allclose(x[-3:] * cosine + partner * sine, want, atol=1e-12)


class Full(unittest.TestCase):
    def test_banks_differ_and_picks_are_distinct(self):
        built = [3, 1, 4, 15, 9, 2, 6, 5, 35, 8, 7, 47]
        source, pick = full.arrange(40, 152, built)
        self.assertEqual(source.shape, (40, 152))
        self.assertTrue((source[:, -12:] == built).all())
        self.assertEqual(len({tuple(s) for s in source}), 40)
        for bank in source:
            self.assertEqual(set(bank), set(range(48)))
        for places in pick.reshape(-1, full.SLOTS):
            self.assertEqual(len(set(places)), full.SLOTS)
            self.assertLess(places.max(), 152)


class Loops(unittest.TestCase):
    """The loops in C against what they stand for."""

    def test_packing_in_c_gives_the_same_bytes(self):
        random = np.random.default_rng(8)
        for rows, cols, top in ((16, 64, 1), (512, 2048, 5), (256, 192, 7)):
            q = np.clip(
                np.round(random.standard_normal((rows, cols)) * top / 3), -top, top
            )
            q = q.astype(np.int8)
            count = np.append(
                np.bincount(q.reshape(-1) + top, minlength=2 * top + 1), 0
            )
            book = huffman.book(count)
            data, starts = huffman.encode(q, *book)
            self.assertEqual((data, starts), huffman.pack(q, *book))
            np.testing.assert_array_equal(
                huffman.decode(data, starts, q.shape, *book), q
            )
        with self.assertRaises(ValueError):
            huffman.pack(q + np.int8(1), *book)

    def test_a_patch_rebuilds_the_new_file(self):
        random = np.random.default_rng(10)
        old = random.integers(0, 256, 300_000, np.uint8).tobytes()
        other = random.integers(0, 256, 5_000, np.uint8).tobytes()
        moved = old[200_001:] + other + old[7:90_000] + b"\0" * 777 + old[:100]
        for new, most in ((moved, 7_000), (old, 100), (other, 5_100), (b"", 0)):
            out = np.empty(len(new) + 4096, np.uint8)
            n = converse.differ()(old, len(old), new, len(new), converse.pointer(out))
            self.assertLessEqual(n, most)
            patch, at, got = out[:n].tobytes(), 0, b""
            while at < len(patch):  # As patch.cpp does on the phone.
                start, size = struct.unpack_from("<QQ", patch, at)
                at += 16
                if start == 2**64 - 1:
                    got, at = got + patch[at : at + size], at + size
                else:
                    got += old[start : start + size]
            self.assertEqual(got, new)

    def test_one_round_of_the_fit(self):
        random, top = np.random.default_rng(9), 7
        w = (random.standard_normal((32, 128)) * 3).astype(np.float32)
        w[3, 5], w[4, 6] = 40, -500
        best = np.floor(np.arange(-256 * 8, 256 * 8 + 1) / 256 + 0.5).astype(np.int8)
        q, count, scale = huffman.assign(
            w, np.ones((32, 1)), np.clip(best, -7, 7), top, 8
        )
        # The table has steps of 1/256, so a value that close to a tie may go either way.
        near = (np.abs(w) <= 7.4) & (np.abs(w % 1 - 0.5) > 1 / 128)
        np.testing.assert_array_equal(q[near], np.clip(np.floor(w[near] + 0.5), -7, 7))
        self.assertEqual((q[3, 5], q[4, 6]), (40, -127))
        self.assertEqual(count.sum(), w.size)
        self.assertEqual(count[-1], (np.abs(q.astype(int)) > 7).sum())
        want = (w * q).sum(1) / (q.astype(float) ** 2).sum(1)
        np.testing.assert_allclose(scale[:, 0], want, rtol=1e-5)


class Whole(unittest.TestCase):
    """The reference for all layers and the plan that joins the networks."""

    def test_state_in_c_equals_the_formula(self):
        random = np.random.default_rng(5)
        shape = (11, 3, whole.DIM)
        q, k, v = (random.standard_normal(shape).astype(np.float32) for _ in range(3))
        left, beta = (random.random(shape[:2]).astype(np.float32) for _ in range(2))
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        got = whole.recur([0, 4, 11], q, k, v, left, beta)
        for start, end in ((0, 4), (4, 11)):  # Each text starts from an empty state.
            state = np.zeros((3, whole.DIM, whole.DIM))
            for t in range(start, end):
                state *= left[t][:, None, None]
                new = (v[t] - np.einsum("hij,hj->hi", state, k[t])) * beta[t][:, None]
                state += new[:, :, None] * k[t][:, None]
                want = np.einsum("hij,hj->hi", state, q[t])
                np.testing.assert_allclose(got[t], want, atol=2e-4)

    def test_words_equal_the_engine_one_token_at_a_time(self):
        random, h = np.random.default_rng(6), whole.H
        given = random.standard_normal((12, h)).astype(np.float32)
        r = random.standard_normal((12, 4, h)).astype(np.float32)
        big = {
            "ple.key": random.standard_normal((4 * h, h)) / 45,
            "ple.value": random.standard_normal((h, h)) / 45,
        }
        small = {
            f"ple.norm_{n}": random.standard_normal(4 * h) / 5
            for n in ("key", "query", "conv")
        }
        small["ple.conv1d"] = random.standard_normal(16 * h) / 5
        w = mock.Mock(
            matrix=lambda n: big[n], small=lambda n: small[n], bias=lambda n: 0
        )
        run = whole.Pass([[0] * 7, [0] * 5])
        with mock.patch.object(whole, "looked_up", side_effect=[given[:7], given[7:]]):
            got = run.words(w, r)
        kernel, old = small["ple.conv1d"].reshape(-1, 4), []
        for t in range(12):
            old = [] if t in (0, 7) else old
            gated, normal = [], []
            value = big["ple.value"] @ given[t]
            for c in range(4):
                part = slice(c * h, (c + 1) * h)
                norm = lambda x, n, part=part: (
                    x
                    / np.sqrt((x * x).mean() + 1e-6)
                    * (1 + small[f"ple.norm_{n}"][part])
                )
                key, query = (
                    norm(big["ple.key"][part] @ given[t], "key"),
                    norm(r[t, c].astype(float), "query"),
                )
                s = key @ query / np.sqrt(h)
                gated.append(
                    value / (1 + np.exp(-np.sign(s) * np.sqrt(max(abs(s), 1e-6))))
                )
                normal.append(norm(gated[-1], "conv"))
            old.append(np.concatenate(normal))
            mixed = sum(
                kernel[:, 3 - b // 3] * old[-1 - b]
                for b in (0, 3, 6, 9)
                if b < len(old)
            )
            want = (
                r[t].reshape(-1) + np.concatenate(gated) + mixed / (1 + np.exp(-mixed))
            )
            np.testing.assert_allclose(got[t].reshape(-1), want, atol=1e-4)

    def test_each_network_reads_what_the_one_before_wrote(self):
        shared = {"r0", "r1", "share0", "share1"}
        written = {}
        for n in range(whole.LAYERS + 1):
            rows = [ln.split() for ln in join.plan(n).splitlines()]
            reads, writes = (
                [r[1:] for r in rows if r[0] == kind] for kind in ("in", "out")
            )
            if n:
                for name in (f"r{(n - 1) % 2}", f"share{(n - 1) % 2}", f"bank{n - 1}"):
                    self.assertIn(written[name], [r[1:] for r in reads if r[0] == name])
            self.assertFalse(
                {r[0] for r in reads} & {w[0] for w in writes},
                "a buffer is read and written at once",
            )
            places = sorted(
                (name, int(at), int(at) + int(size)) for name, at, size in writes
            )
            for (a, _, end), (b, start, _) in itertools.pairwise(places):
                self.assertTrue(
                    a != b or start >= end, f"outputs of network {n} overlap"
                )
            written = {
                r[0]: r[1:] for r in writes if r[0] in shared or r[0].startswith("bank")
            }

    def test_words_with_one_huge_channel_keep_their_digits(self):
        random = np.random.default_rng(11)
        w = random.standard_normal((40, whole.H)).astype(np.float32) / 300
        w[::4, 1812] = 25 / 300  # As in the real table, where common words have such channels.
        raw = (w.view(np.uint32) >> 16).astype("<u2")
        exact = whole.wide(raw)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(whole, "FOLDER", Path(folder)),
            mock.patch.object(join, "PHONE", Path(folder) / "phone"),
            mock.patch.object(whole, "embedding", lambda: [raw[:25], raw[25:]]),
        ):
            join.PHONE.mkdir()
            s = (np.abs(exact).max(1, keepdims=True) / 127).astype(np.float16)
            q = np.clip(np.round(exact / s.astype(np.float32)), -127, 127)
            q.astype(np.int8).tofile(join.PHONE / "words.q8")
            s.tofile(join.PHONE / "words.scale")
            join.finer()
            ids = [0, 39, 4, 1, 4]
            got = whole.embed_ours(ids)
        error = np.linalg.norm(got - exact[ids], axis=1) / np.linalg.norm(exact[ids], axis=1)
        self.assertLess(error[[0, 2, 4]].max(), 5e-4)  # These have a finer row.
        self.assertLess(error.max(), 0.01)

    def test_packed_experts_come_back(self):
        random = np.random.default_rng(7)
        q = random.integers(-5, 6, (2, 3, whole.H * 512), np.int8)
        s = random.random((2, 3072)).astype(np.float16)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(whole, "OURS", Path(folder)),
        ):
            (Path(folder) / "4").mkdir()
            two = (q + 8).astype(np.uint8)
            (two[..., ::2] | two[..., 1::2] << 4).tofile(Path(folder) / "4/experts.q4")
            s.tofile(Path(folder) / "4/experts.scale.f16")
            gate, up, down = whole.Ours(4).expert(1)
        for got, j, rows, first in (
            (gate, 0, 512, 0),
            (up, 1, 512, 512),
            (down, 2, whole.H, 1024),
        ):
            want = (
                q[1, j].reshape(rows, -1)
                * s[1, first : first + rows, None].astype(np.float32)
                / 64
            )
            np.testing.assert_allclose(got, want, rtol=1e-6)


class Draft(unittest.TestCase):
    """The drafter's reference, and the buffers that its network shares with the others."""

    def test_counts_passes_by_hand(self):
        ids = [9, 1, 2, 3, 4, 5, 6]
        guess = [[1, 2, 0], [0, 0, 0], [0, 0, 0], [4, 5, 6], [0, 0, 0], [0, 0, 0]]
        # After 9 come two right guesses and the word 3. After 3 come three right ones, which end the text.
        self.assertEqual(draft.follow(guess, ids, 0, 4), (6, 2))
        # With two tokens a pass: 9 gives 1 and 2, then 3 alone, 4 and 5, and 6 alone.
        self.assertEqual(draft.follow(guess, ids, 0, 2), (6, 4))
        self.assertEqual(draft.follow(guess, ids, 0, 1), (6, 6))

    def test_two_taps_equal_plain_loops(self):
        random = np.random.default_rng(12)
        x, dyn, base = (random.standard_normal(n) for n in ((3, 4, whole.H), (3, 4, 256), (2, whole.H)))
        got = draft.mixed(x, dyn, base)
        for block, row, c in itertools.product(range(3), range(4), (0, 15, 16, 2047)):
            want = (base[0, c] + dyn[block, row, c // 16]) * x[block, row, c]
            if row:
                want += (base[1, c] + dyn[block, row, 128 + c // 16]) * x[block, row - 1, c]
            self.assertAlmostEqual(got[block, row, c], want)

    def test_positions_turn_like_complex_numbers(self):
        random = np.random.default_rng(13)
        x = random.standard_normal((5, draft.DIM))
        got, half = draft.turn(x, np.arange(5) + 700), draft.DIM // 2
        for t, i in itertools.product(range(5), (0, 1, 40, 63)):
            want = complex(x[t, i], x[t, i + half]) * np.exp(1j * (700 + t) * 1e7 ** (-2 * i / draft.DIM))
            self.assertAlmostEqual(got[t, i], want.real, places=5)
            self.assertAlmostEqual(got[t, i + half], want.imag, places=5)

    def test_network_reads_what_the_target_wrote(self):
        rows = [ln.split() for ln in draft.plan().splitlines()]
        wants = {name: (at, size) for kind, name, at, size in rows if kind == "in" and name.startswith("tap")}
        wrote = {size for b in steps.SLOTS for _, name, at, size in steps.entries("delta", b, 12) if name == "tap"}
        self.assertEqual(wants, {f"tap{k}": ("0", str(max(wrote))) for k in range(draft.LAYERS)})
        self.assertEqual(draft.ROWS, max(steps.SLOTS))
        self.assertEqual(sorted({int(at) for kind, name, at, _ in rows if name == "memory"}), [k * 2 * 2 * draft.PAST * draft.DIM for k in range(10)])

    @unittest.skipUnless(whole.TABLE.with_name("qwen4-35b-dflash2-tarkh-v2.5.pack").exists(), "Needs a file of Tarkh's weights")
    def test_every_word_is_scored_once(self):
        # The network scores the listed words, and the CPU any other word that the text has said.
        listed = draft.short()
        self.assertEqual((len(listed), len(set(listed.tolist()))), (draft.LISTED, draft.LISTED))
        self.assertEqual(listed[: len(draft.usual())].tolist(), draft.usual().tolist())
        parts = [(int(at), int(size)) for kind, name, at, size in (ln.split() for ln in draft.plan().splitlines()) if name == "guesses"]
        self.assertEqual([at for at, _ in parts], [k * parts[0][1] for k in range(draft.PARTS)])
        self.assertEqual(sum(size for _, size in parts), 2 * (draft.ROWS - 1) * draft.LISTED)


class Steps(unittest.TestCase):
    """One network for all layers of a kind."""

    folder = Path(__file__).resolve().parents[1] / "npu"

    def test_each_step_reads_what_the_one_before_wrote(self):
        for b in steps.SLOTS:
            sizes = [{(way, s): size for way, s, at, size in steps.entries(kind, b, 12)} for kind in ("first", "words", "delta", "attention", "last")]
            for before, after in itertools.product(sizes[:-1], sizes[1:]):
                for name in ("r", "x", "share"):
                    self.assertEqual(before["out", f"{name}_out"], after["in", f"{name}_in"])

    def test_header_and_script_agree(self):
        header, chat = ((self.folder / n).read_text() for n in ("steps.h", "chat.cpp"))
        names = re.search(r"enum Symbol \{ (.*), SYMBOLS \}", header)[1].lower().replace("words_", "words").replace("past_", "past").split(", ")
        self.assertEqual(names, list(steps.SYMBOLS))
        buffers = re.search(r"NAMES\[\] = \{(.*?)\};", header)[1].replace('"', "").split(", ")
        planned = {ln.split()[1] for kind in ("first", "words", "delta", "attention", "asks", "looks", "last") for ln in steps.plan(kind, 4, 12).splitlines()}
        self.assertEqual(planned | {"rows0.in", "rows0.out"}, set(buffers))  # The last two are for prompts.
        number = lambda name: int(re.search(rf"\b{name} = (\d+)", chat)[1])
        self.assertEqual([number(n) for n in ("UPDATE", "KEYS_AT", "RATE", "BACK", "KEPT_BYTES")], [steps.KEPT[n] for n in ("update", "keys", "rate", "back", "size")])
        self.assertEqual(number("MOST"), steps.MOST)
        self.assertLessEqual(max(max(s) for s in steps.SLOTS.values()), int(re.search(r"SLOTS = (\d+)", chat)[1]))
        self.assertIn(f"TAP_BYTES = {2 * whole.H * steps.MOST}", header)

    def test_rare_experts_are_the_ones_with_a_third_form(self):
        # spread.py makes it from a rank on, and chat.cpp must not ask for it below that.
        text = Path("npu/chat.cpp").read_text()
        warm = re.search(r'setting\("WARM", (\w+)\)', text)[1]
        self.assertGreaterEqual(spread.EXPERTS if warm == "EXPERTS" else int(warm), spread.RARE)

    def test_an_expert_comes_from_the_folder_of_its_rank(self):
        ranks = np.tile(np.arange(256)[::-1], (whole.LAYERS, 1))  # Expert 255 is used most.
        with tempfile.TemporaryDirectory() as folder:
            for value, name in enumerate(("some", "more", "rest"), 1):
                here = Path(folder) / name / "3"
                here.mkdir(parents=True)
                np.full(256 * 3 * whole.H * 256, 0x11 * (8 + value), np.uint8).tofile(here / "experts.q4")
                np.full(256 * 3072, 64, np.float16).tofile(here / "experts.scale.f16")
            forms = [("some", 40), ("more", 128), ("rest", 256)]
            with mock.patch.multiple(whole, FOLDER=Path(folder), FORMS=forms, ranks=lambda: ranks):
                layer = whole.Ours(3)
                for expert, value in ((255, 1), (216, 1), (215, 2), (128, 2), (127, 3), (0, 3)):
                    for matrix in layer.expert(expert):
                        self.assertTrue((matrix == value).all(), expert)

    def test_a_program_keeps_what_its_addresses_mean(self):
        # A list with a constant, a matrix of its own, a word that steps.h writes, scratch memory and memory on the chip.
        random = np.random.default_rng(7)
        base, data = 0x76160000, random.integers(0, 256, 32 * 6000, np.uint8)
        load = [0] * 65
        load[34:43] = [base + 1000 + 10 * k for k in range(9)]
        bias, given, spill, chip = [0] * 13, [0] * 13, [0] * 22, [0] * 27
        bias[8], given[8], spill[18], chip[12] = base + 130, base + 5000, 0x7BB3AE00, 0x102500
        commands = [(2, load), (1, bias), (1, given), (3, spill), (9, chip)]
        words = np.array([w for k, (op, body) in enumerate(commands) for w in (mdla.header(k, op, body), *body)] + [0] * 7, "<u4")
        taken = steps.Taken.__new__(steps.Taken)
        taken.base, taken.size, taken.lists, taken.pieces = base, 6000, [words, np.zeros(1024, "<u4")], [(base, data)]
        taken.words = [(0, 66 + 1 + 8, bias[8]), (0, 66 + 14 + 1 + 8, given[8])]
        taken.loads = [(0, 1, load)]
        out = steps.program(taken, {(0, 66 + 14 + 1 + 8)})
        lists, own, spills, room, size, *used = out[:7].tolist()
        self.assertEqual((lists, own, spills, used), (2, 10, 1, [len(words) - 7, 0]))
        moves = out[7 : 7 + 3 * (own + spills)].reshape(-1, 3).tolist()
        body, numbers = out[7 + 3 * (own + spills) :][: used[0]], out[-8 * size :].tobytes()
        self.assertEqual(body.tolist(), words[: used[0]].tolist())
        for n, place, at in moves[:own]:
            old = int(words[place]) - base
            self.assertEqual((n, at % 128 * 32 % 1024), (0, old % 128 * 32 % 1024))
            if place != 43:  # The end of the matrix, behind which another constant may lie.
                self.assertEqual(numbers[32 * at : 32 * at + 32], data[32 * old : 32 * old + 32].tobytes())
        self.assertEqual(moves[own:], [[0, 66 + 14 + 14 + 1 + 18, 0]])
        self.assertGreater(room, 0)

    def test_the_program_uses_as_many_experts_as_the_model_was_made_for(self):
        chat = (self.folder / "chat.cpp").read_text()
        most = int(re.search(r"FULL_TOP = (\d+);", chat)[1])
        self.assertEqual((most, whole.CHOSEN), (8, 8))  # num_experts_per_tok in the model's config.json.
        self.assertIn("static u32 TOP = FULL_TOP;", chat)
        self.assertGreaterEqual(int(re.search(r"SLOTS = (\d+)", chat)[1]), max(max(some) for some in steps.SLOTS.values()))
        for b, some in steps.SLOTS.items():  # The largest network of a width drops no guess that is worth keeping.
            self.assertGreaterEqual(max(some), min(7 * b, most * b))

    def test_replies_to_long_texts(self):
        chat, header, sights = ((self.folder / n).read_text() for n in ("chat.cpp", "prompt.h", "sights.h"))
        usual, long, block, small, large = (int(re.search(rf"\b{n} = (\d+)", chat)[1]) for n in ("USUALLY", "LONG", "BLOCK", "SMALLER", "PLACES"))
        self.assertEqual((usual, long, block), (steps.SPAN, join.LONG, prompt.BLOCK))
        self.assertEqual({"": small, ".more": large}, steps.PLACES)
        self.assertIn(f"STRIDE = ({1 << 20 >> 20} << 20) + ({(prompt.STRIDE - (1 << 20)) >> 10} << 10);", header)
        self.assertGreater(prompt.STRIDE, max(int(at) + int(size) - 1 for _, name, at, size in (ln.split() for ln in prompt.plan("look").splitlines()) if name.startswith("look0")))
        group, chosen = (int(re.search(rf"\b{n} = (\d+)", sights)[1]) for n in ("GROUP", "CHOSEN"))
        self.assertEqual(group * chosen, whole.BUDGET)
        self.assertFalse([n for n in (*steps.PLACES.values(), block) if n % (2 * group)])
        self.assertNotIn(4088, steps.PLACES.values())  # That network ends with error 5.
        kinds = {(kind, b, slots) for kind, b, slots, *_ in steps.wanted()}
        for b, some in steps.SLOTS.items():  # The first half of an attention layer has every size, and the second has no experts.
            self.assertLessEqual({("asks", b, slots) for slots in some} | {("looks", b, 0)}, kinds)
        for name, seen in steps.PLACES.items():  # All see the same places, one line behind the other.
            own = [(at, size) for _, symbol, at, size in steps.entries("looks", 8, 0, f"looks.8.0{name}") if symbol == "own"]
            self.assertEqual(own, [(512 * large * k, 512 * seen) for k in range(4)])

    def test_the_second_half_reads_what_the_first_wrote(self):
        for b in steps.SLOTS:
            asks, looks, usual = ({(way, s): size for way, s, _, size in steps.entries(kind, b, slots)} for kind, slots in (("asks", 12), ("looks", 0), ("attention", 12)))
            for name in ("r", "x", "share"):
                self.assertEqual(asks["in", f"{name}_in"], usual["in", f"{name}_in"])
                self.assertEqual(asks["out", f"{name}_mid"], looks["in", f"{name}_mid"])
                self.assertEqual(looks["out", f"{name}_out"], usual["out", f"{name}_out"])

    def test_each_token_sees_what_the_model_chooses(self):
        # The phone's own code over a text that goes through passes of random size, of which some tokens are given up. Rounding
        # to FP16 decides a few of the closest calls the other way.
        random = np.random.default_rng(5)
        count, size = 2300, 5 * whole.INDEX
        with tempfile.TemporaryDirectory() as folder:
            built = Path(folder) / "sights.so"
            subprocess.run(["g++", "-std=c++20", "-O2", "-shared", "-fPIC", self.folder / "host/sights.cpp", "-o", built], check=True)
            code = ctypes.CDLL(str(built))
            slow = np.cumsum(random.standard_normal((count, size)), 0) / 8 + random.standard_normal((count, size))
            asked = (slow + 6).astype(np.float16)  # Without a common part many groups score exactly zero, and any of them would do.
            gains = {k: random.uniform(-0.3, 0.3, whole.INDEX).astype(np.float16) for k in "qk"}
            w = mock.Mock(tensor=lambda *_: np.eye(size, dtype=np.float32), small=lambda name: gains[name[-11]].astype(np.float32))
            want = ~whole.unseen(w, asked.astype(np.float32)) & np.tri(count, dtype=bool)
            query, key = ((1 + gains[k].astype(np.float32)).astype(np.float16) for k in "qk")
            width, kept = [], []
            while sum(kept) < count:
                width.append(min(int(random.integers(1, 9)), count - sum(kept)))
                kept.append(int(random.integers(1, width[-1] + 1)))
            width, kept, address = np.array(width, "<i4"), np.array(kept, "<i4"), lambda a: a.ctypes.data_as(ctypes.c_void_p)
            for places in ((3576, 5624), (2112, 3576)):  # With the second pair, groups move between the small and the large part.
                got = np.zeros((count, count), np.uint8)
                self.assertEqual(code.replies(address(asked), count, address(query), address(key), address(width), address(kept), len(width), 8, *places, address(got)), 0)
                self.assertEqual(got.sum(1).tolist(), want.sum(1).tolist())
                self.assertLess((got != want).sum(), 1e-4 * want.sum())
            groups = np.zeros((count, count // 4 + 1), np.uint8)
            code.lots(address(asked), count, address(query), address(key), prompt.WIDE, address(groups))
            for t in range(whole.BUDGET, count):
                done = (t + 1) // 4
                self.assertLess((np.repeat(groups[t, :done], 4) != want[t, : 4 * done]).sum(), 0.01 * whole.BUDGET)

    def test_blocks_of_the_cache_add_up_to_the_whole(self):
        # What `gather` in prompt.h does: a block weighs e to its best score, over the share that this score had in the block.
        random = np.random.default_rng(6)
        score, value = 6 * random.standard_normal(96), random.standard_normal((96, 8))
        share = lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum()
        score[random.random(96) < 0.3] = -1000
        score[32:64] = -1000  # A block without any token that counts.
        best, part, read = zip(*((s.max(), share(s).max(), share(s) @ v) for s, v in zip(score.reshape(3, 32), value.reshape(3, 32, 8))))
        weight = np.exp(np.array(best) - max(best)) / part
        np.testing.assert_allclose((weight / weight.sum()) @ np.array(read), share(score) @ value, atol=1e-9)

    def test_prompts_have_the_form_that_the_model_was_trained_on(self):
        seen = []
        words = mock.Mock(encode=lambda text, add_special_tokens: seen.append(text) or mock.Mock(ids=[1]))
        converse.tokens(words, "Hello\n")
        self.assertEqual(seen, ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello\n<|im_end|>\n<|im_start|>assistant\n<think></think>"])

    def test_every_program_fits_a_loaded_network(self):
        self.assertTrue(all(slots in steps.SLOTS[b] for b, slots in steps.HOSTS))
        length = {}
        for kind, b, slots, _, name in steps.wanted():
            if kind in steps.GROUPS and ".of" not in name:
                if not (steps.FOUND / f"{name}.words").exists():
                    self.skipTest("The networks were not taken apart here")
                lists = [list(mdla.commands(w.tolist())) for w in steps.Taken(steps.FOUND / name).lists]
                length[kind, b, slots, name] = sorted(at // 4 + 1 + len(body) for at, _, body in (c[-1] for c in lists if c))
        for (kind, b, slots, name), mine in length.items():
            hosts = [other for one, other in length.items() if one[0] == kind and steps.is_host(*one)]
            self.assertTrue(any(all(a <= h for a, h in zip(mine, host)) for host in hosts), name)

    def test_what_a_step_leaves_behind_does_not_overlap(self):
        for kind in ("delta", "attention"):
            for b in steps.SLOTS:
                parts = sorted((at, at + -(-size // 8) * 8) for _, name, at, size in steps.entries(kind, b, 12) if name == "kept")
                for (_, end), (start, _) in itertools.pairwise(parts):
                    self.assertLessEqual(end, start)
                self.assertLessEqual(parts[-1][1], steps.KEPT["size"])

    def test_tokens_corrected_for_each_other_in_closed_form(self):
        # `resolved` in layer.cpp works out W / (1 + L) with products only. L is strictly lower triangular.
        random = np.random.default_rng(3)
        for b in (2, 3, 4, 6, 8):
            w, low = np.tril(random.standard_normal((b, b))), np.tril(random.standard_normal((b, b)), -1)
            got, power, reach = w, low, 1
            while reach < b:
                got, power, reach = got + (-1 if reach == 1 else 1) * got @ power, power @ power, 2 * reach
            np.testing.assert_allclose(got, w @ np.linalg.inv(np.eye(b) + low), atol=1e-9)

    def test_dummies_can_be_told_apart(self):
        for name in {n for some in steps.LARGE.values() for n in some}:
            q = prompt.thin((256, 512), steps.matrix_number(name))
            bits = np.where(q == 0, 1, 2).sum(1)
            streams = [int(bits[2 * s :: 16].sum() + bits[2 * s + 1 :: 16].sum()) for s in range(8)]
            body = [0] * 65
            body[34:43] = np.cumsum([0, *streams]).tolist()
            self.assertEqual(steps.dummy(body), steps.matrix_number(name))
        for some in steps.LARGE.values():
            self.assertEqual(len({steps.matrix_number(n) for n in some}), len(some))

    def test_gaps_that_the_compiler_left_do_not_count(self):
        random = np.random.default_rng(5)
        a = random.bytes(4096)
        b = b"".join(a[k : k + 32] + random.bytes(96) for k in range(0, 4096, 128))
        self.assertEqual(steps.alike(a, a), 128)
        self.assertEqual(steps.alike(a, b), 32)
        self.assertEqual(steps.alike(a, random.bytes(4096)), 0)


class Prompt(unittest.TestCase):
    """The wide networks that read a prompt, and what prompt.h and matrix.h make of DeltaNet."""

    def test_a_lot_at_once_equals_token_by_token(self):
        # What the NPU gives for a lot is worked out from the state before it. The CPU solves the rest.
        random = np.random.default_rng(14)
        n, d = 24, whole.DIM
        q, k, v = random.standard_normal((3, 3 * n, d))
        q, k = (a / np.linalg.norm(a, axis=1, keepdims=True) for a in (q, k))
        left, beta = random.random((2, 3 * n))
        left[[5, 30]] = 0, 1e-12  # Some heads forget everything at once.
        want = whole.recur([0, 3 * n], q[:, None], k[:, None], v[:, None], left[:, None], beta[:, None])[:, 0]
        state, write, keys, rest = np.zeros((d, d)), np.zeros((n, d)), np.zeros((n, d)), 1
        for a in range(0, 3 * n, n):
            lot = slice(a, a + n)
            state = rest * state + write.T @ keys  # This is what the network `state` returns, and the next two lines.
            seen_k, seen_q = k[lot] @ state.T, q[lot] @ state.T
            like_k, like_q = k[lot] @ k[lot].T, q[lot] @ k[lot].T
            between = np.array([[np.prod(left[a + e + 1 : a + t + 1]) if e <= t else 0 for e in range(n)] for t in range(n)])
            all_left, write = np.cumprod(left[lot]), np.zeros((n, d))
            for t in range(n):
                sees = all_left[t] * seen_k[t] + (between[t, :t] * like_k[t, :t]) @ write[:t]
                write[t] = beta[a + t] * (v[a + t] - sees)
                got = all_left[t] * seen_q[t] + (between[t, : t + 1] * like_q[t, : t + 1]) @ write[: t + 1]
                np.testing.assert_allclose(got, want[a + t], atol=1e-4)
            write, keys, rest = write * between[-1][:, None], k[lot], all_left[-1]

    def test_plans_have_no_gaps_and_fit(self):
        for name in prompt.PARTS:
            rows = [ln.split() for ln in prompt.plan(name).splitlines()]
            for kind in ("in", "out"):
                own = sorted((int(at), int(at) + int(size)) for k, buffer, at, size in rows if k == kind and buffer == f"{name}0.{kind}")
                self.assertTrue(own, name)
                self.assertEqual(own[0][0], 0)
                for (_, end), (start, _) in itertools.pairwise(own):
                    self.assertLessEqual(end, start, name)
                    self.assertLess(start - end, 8192, name)
                self.assertFalse({buffer for k, buffer, *_ in rows if k == kind} - {f"{name}0.{kind}", "cache", *(["ask0.out"] if name == "look" else [])})

    def test_attention_sees_the_cache_of_the_steps(self):
        whole_cache = [(at, at + size) for _, name, at, size in steps.entries("attention", 4, 12) if name == "own"]
        self.assertEqual([at for at, _ in whole_cache], [2 * whole.WIDE * steps.SPAN * k for k in range(4)])  # Keys of both heads, then values.
        for (_, end), (start, _) in itertools.pairwise(whole_cache):
            self.assertLessEqual(end, start)
        for name, seen in prompt.SEEN.items():
            self.assertEqual((seen + prompt.WIDE) % 8, 0)  # Else the compiled network is wrong without an error.
            rows = (ln.split() for ln in prompt.plan(name).splitlines())
            self.assertEqual([int(at) for _, buffer, at, _ in rows if buffer == "cache"], [at for at, _ in whole_cache])
        # A lot can start at any multiple of a lot, and the last network must see as far back.
        self.assertGreaterEqual(max(prompt.SEEN.values()) + prompt.WIDE, steps.SEEN)

    def test_each_head_finds_how_much_of_its_state_is_left(self):
        # {32, 1, 1} is an input of one number a row, and rows begin at multiples of 16 bytes. Side by side, 28 of 32 heads read zeros.
        header = (Path(__file__).resolve().parents[1] / "npu" / "prompt.h").read_text()
        apart = int(re.search(r"APART = (\d+);", header)[1])
        self.assertEqual(apart * 2 % 16, 0)
        self.assertIn("in[h * APART] = all", header)
        self.assertIn("std::fill(wrote, wrote + VALUES * APART, half(1))", header)
        rows = [ln.split() for ln in prompt.plan("state", 0).splitlines()]
        inside = sorted(int(at) for way, buffer, at, _ in rows if (way, buffer) == ("in", "state0.in"))
        self.assertLessEqual(whole.VALUES * apart * 2, inside[1])  # What was written comes behind them.

    def test_programs_and_scripts_agree_on_sizes(self):
        folder = Path(__file__).resolve().parents[1] / "npu"
        header, chat = ((folder / n).read_text() for n in ("prompt.h", "chat.cpp"))
        number = lambda text, name: int(re.search(rf"\b{name} = (\d+)", text)[1])
        self.assertEqual(number(header, "LOT"), prompt.WIDE)
        self.assertEqual((number(chat, "USUALLY"), number(chat, "LONG")), (join.SPAN, join.LONG))
        self.assertEqual(draft.PAST, join.SPAN)
        light, heavy = prompt.EXPERTS["light"], prompt.EXPERTS["heavy"]
        self.assertEqual([number(header, n) for n in ("SMALL_ONES", "MIDDLE_ONES", "LARGE_ONES")], [light[0][0], light[1][0], heavy[0][0]])
        for seen in prompt.SEEN.values():
            self.assertIn(f"{seen}", re.search(r"static u32 sight.*", header)[0])
        matrices = re.search(r"enum Matrix \{ (.*), MATRICES", header)[1].split(", ")
        self.assertEqual([m.lower() for m in matrices], [m.replace(".", "_").replace("delta_z", "z") for m in prompt.MATRICES])

    def test_thin_matrices_can_be_told_apart(self):
        sizes = {}
        for k in range(3 * sum(n for n, _ in prompt.EXPERTS["light"])):
            q = prompt.thin((512, 256), k)
            bits = np.where(q == 0, 1, 2).sum(1)
            streams = tuple(int(bits[2 * s :: 16].sum() + bits[2 * s + 1 :: 16].sum()) for s in range(8))
            base = np.median(streams[4:])
            sizes[k] = tuple(round((x / base - 1) / 0.028) for x in streams[:4])
            self.assertEqual(sizes[k], tuple(k >> 2 * s & 3 for s in range(4)))
        self.assertEqual(len(set(sizes.values())), len(sizes))


class ServeTest(unittest.TestCase):
    """The server mode of the engine, with a machine that only pretends (npu/host/serve.cpp)."""

    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "npu"
        cls.place = tempfile.TemporaryDirectory()
        built = Path(cls.place.name) / "serve.so"
        subprocess.run(["g++", "-std=c++20", "-O2", "-shared", "-fPIC", folder / "host/serve.cpp", "-o", built, "-lpthread"], check=True)
        cls.code = ctypes.CDLL(str(built))

    @classmethod
    def tearDownClass(cls):
        cls.place.cleanup()

    def chats(self, seed, shelf="", room=1 << 30, spoil=0, most=1000):
        """The share of the tokens that had to be read. Every answer is checked against a machine that reads all."""
        read, asked = ctypes.c_uint(0), ctypes.c_uint(0)
        where = f"{self.place.name}/{shelf}{seed}" if shelf else ""
        self.code.chats.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int]
        self.assertEqual(self.code.chats(seed, 300, ctypes.byref(read), ctypes.byref(asked), where.encode(), room, spoil, most), 0)
        return read.value / asked.value

    def free_port(self):
        """A port that is free together with the next one, where the keeper's engines listen."""
        while True:
            with socket.socket() as a, socket.socket() as b:
                a.bind(("127.0.0.1", 0))
                try:
                    b.bind(("127.0.0.1", a.getsockname()[1] + 1))
                except OSError:
                    continue
                return a.getsockname()[1]

    def test_a_chat_goes_on_as_if_it_was_read_from_the_start(self):
        for seed in (2, 3, 4):
            alone, kept = self.chats(seed), self.chats(seed, "shelf")  # The latter are put away, and taken out by another one.
            self.assertLess(alone, 0.4)
            self.assertLess(kept, 0.8 * alone)  # Some 50 chats take turns, and 12 are kept.
            self.assertLess(self.chats(seed, "few", most=8), 0.5 * self.chats(seed, most=8))
            self.assertLess(self.chats(seed, "little", room=60_000), alone)
            self.chats(seed, "broken", spoil=1)

    def test_words_are_drawn_as_in_vllm(self):
        def plain(score, heat, few, share, least):
            order = np.argsort(-score, kind="stable")[:few]
            p = np.exp((score[order] - score.max()) / heat)
            stay = (np.cumsum(p) - p < share * p.sum()) & (p >= least)
            stay[0] = True
            return order[stay], p[stay] / p[stay].sum()

        rng = np.random.default_rng(5)
        ids, p = np.zeros(64, np.int32), np.zeros(64, np.float32)
        self.code.chances.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
        for heat, few, share, least in ((1, 20, 0.95, 0), (0.7, 20, 0.8, 0), (1.5, 64, 1, 0), (1, 1, 1, 0), (0.6, 40, 0.99, 0.05), (1, 20, 1e-6, 0)):
            for spread in (0.3, 2, 8):
                score = (rng.normal(size=64) * spread).astype(np.float32)
                n = self.code.chances(score.ctypes, 64, f"t={heat} k={few} p={share} m={least}".encode(), ids.ctypes, p.ctypes)
                want, chance = plain(score.astype(float), heat, few, share, least)
                np.testing.assert_array_equal(ids[:n], want)
                np.testing.assert_allclose(p[:n], chance, atol=1e-5)

    def test_guesses_leave_the_chances_as_they_are(self):
        rng = np.random.default_rng(3)
        n, rounds = 5, 400_000
        mine, its = (rng.dirichlet(np.full(n, 0.6), n).astype(np.float32) for _ in range(2))
        mine[mine < 0.05] = 0  # As top-p leaves some words out. The drafter still proposes them.
        mine /= mine.sum(1, keepdims=True)
        its = 0.5 * its + 0.5 * mine
        want = (mine[0][:, None, None] * mine[:, :, None] * mine[None]).astype(float).reshape(-1)
        self.code.ahead.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_uint, ctypes.c_int, ctypes.c_void_p]
        self.code.ahead.restype = ctypes.c_long

        def off(eager):
            """How far the counts are from those that the model alone would give, in standard deviations of chi-square."""
            count = np.zeros(n**3, np.int64)
            self.assertGreater(self.code.ahead(mine.ctypes, its.ctypes, n, rounds, 1, eager, count.ctypes), rounds / 20)
            self.assertEqual(count[want == 0].sum(), 0)
            some = want > 0
            chi = ((count[some] - rounds * want[some]) ** 2 / (rounds * want[some])).sum()
            return (chi - (some.sum() - 1)) / np.sqrt(2 * (some.sum() - 1))

        self.assertLess(off(0), 4)
        self.assertGreater(off(1), 20)  # So this test would see it.

    def test_a_chat_is_forgotten_after_two_weeks(self):
        self.chats(5, "old")
        files = sorted(Path(self.place.name).glob("old5.*"))
        self.assertGreater(len(files), 3)
        aged = files[0].read_bytes()
        when = int.from_bytes(aged[8:16], "little") - 15 * 24 * 3600
        files[0].write_bytes(aged[:8] + when.to_bytes(8, "little") + aged[16:])
        self.code.shelf.argtypes, spare = [ctypes.c_char_p], files[1:]
        self.assertEqual(self.code.shelf(f"{self.place.name}/old5".encode()), len(spare))
        self.assertEqual(sorted(Path(self.place.name).glob("old5.*")), spare)

    def test_the_keeper_starts_an_engine_when_it_is_needed(self):
        program, folder = Path(self.place.name) / "serve", Path(__file__).resolve().parents[1] / "npu"
        subprocess.run(["g++", "-std=c++20", "-O2", "-DPROGRAM", folder / "host/serve.cpp", "-o", program, "-lpthread"], check=True)
        port = self.free_port()
        shelf = Path(self.place.name) / "kept"
        keeper = subprocess.Popen([program, "keep", str(port), "1.5", shelf, "1.2"], stdout=subprocess.PIPE, text=True)
        self.addCleanup(keeper.stdout.close), self.addCleanup(keeper.wait), self.addCleanup(keeper.kill)

        def engines():
            return subprocess.run(["pgrep", "-f", f"serve {port + 1} "], capture_output=True, text=True).stdout.split()

        self.addCleanup(lambda: [os.kill(int(p), 9) for p in engines()])

        def connect(secret="secret"):
            for _ in range(50):
                try:
                    one = socket.create_connection(("127.0.0.1", port), timeout=8)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            f = one.makefile("rw", newline="\n")
            self.addCleanup(one.close), self.addCleanup(f.close)
            f.write(f"ENGINE1 {secret}\n"), f.flush()
            return f, f.readline()

        def ask(f, line, act=None):
            f.write(line + "\n"), f.flush()
            out = []
            while not out or not out[-1].startswith(("DONE", "FAIL")):
                out.append(f.readline())
                self.assertTrue(out[-1], "the connection ended")
                if act:
                    act = act(out[-1])
            return out

        self.assertEqual(connect("wrong")[1], "")
        f, hello = connect()
        self.assertTrue(hello.startswith("HELLO"))
        self.assertEqual(engines(), [])  # Nobody has asked anything.
        ids = " ".join(str(7 * i % 1000) for i in range(400))
        one = ask(f, f"GEN 12 300 {ids}")
        self.assertTrue(one[0].startswith("LOAD 0 "))
        self.assertEqual([x for x in one if not x.startswith("LOAD")][0], "READ 0 400\n")
        two = ask(f, f"GEN 12 300 {ids}")
        self.assertEqual(two[0], "READ 256 400\n")  # It is there, and still has the shared part.
        words = [x for x in one if x.startswith("WORDS")]
        self.assertEqual([x for x in two if x.startswith("WORDS")], words)
        ask(f, f"GEN 12 300 t=0.7 k=20 p=0.8 x=1 t=oh {ids}")
        self.assertEqual((notes := shelf.with_name("kept.room.taste")).read_text(), "0.7 0.8 20")
        ask(f, f"GEN 12 300 {ids}")
        self.assertEqual(notes.read_text(), "0 1 64")  # Each question says it anew.
        time.sleep(2.8)
        self.assertEqual(engines(), [])  # It has left.
        self.assertTrue(shelf.with_name(shelf.name + ".0").exists())
        three = ask(f, f"GEN 12 300 {ids}")
        self.assertTrue(three[0].startswith("LOAD"))
        self.assertIn("READ 256 400\n", three)  # What it knew has come back.
        self.assertEqual([x for x in three if x.startswith("WORDS")], words)

        def crash(line):  # The engine dies in the middle of an answer. The next question starts another one.
            if not line.startswith("WORDS"):
                return crash
            os.kill(int(engines()[0]), 9)

        self.assertTrue(ask(f, f"GEN 50000 300 {ids}", crash)[-1].startswith("FAIL"))
        f.write("WAKE\n"), f.flush(), time.sleep(1.9)
        self.assertEqual([x for x in ask(f, f"GEN 12 300 {ids}") if x.startswith("LOAD")], [])  # It was warned.
        os.kill(int(engines()[0]), 9)
        time.sleep(0.1)
        f.write(f"GEN 12 300 {ids}\n"), f.flush()
        self.assertTrue(f.readline().startswith("LOAD"))
        self.assertTrue(ask(f, "STOP")[-1].startswith("DONE stopped"))  # Taken back while it starts.

    def test_the_engine_leaves_when_nobody_needs_it(self):
        program, folder = Path(self.place.name) / "leaves", Path(__file__).resolve().parents[1] / "npu"
        subprocess.run(["g++", "-std=c++20", "-O2", "-DPROGRAM", folder / "host/serve.cpp", "-o", program, "-lpthread"], check=True)
        ids = " ".join(str(7 * i % 1000) for i in range(400))

        class One:  # A keeper whose engines would stay for a minute, and an app that has asked once.
            def __init__(one, start="0.1", first=True):
                one.port = self.free_port()
                one.shelf = Path(self.place.name) / f"left{one.port}"
                one.keeper = subprocess.Popen([program, "keep", str(one.port), "60", one.shelf, start], stdout=subprocess.DEVNULL)
                self.addCleanup(lambda: [os.kill(int(p), 9) for p in one.engines()])
                self.addCleanup(one.keeper.wait), self.addCleanup(one.keeper.kill)
                one.connect()
                if first:
                    one.ask()

            def engines(one):
                return subprocess.run(["pgrep", "-f", f"serve {one.port + 1} "], capture_output=True, text=True).stdout.split()

            def connect(one):
                for _ in range(100):
                    try:
                        one.line = socket.create_connection(("127.0.0.1", one.port), timeout=8)
                        break
                    except ConnectionRefusedError:
                        time.sleep(0.05)
                one.f = one.line.makefile("rw", newline="\n")
                self.addCleanup(one.line.close), self.addCleanup(one.f.close)
                one.say("ENGINE1 secret")
                self.assertTrue(one.f.readline().startswith("HELLO"))

            def say(one, line):
                one.f.write(line + "\n"), one.f.flush()

            def ask(one, most=12):
                one.say(f"GEN {most} 300 {ids}")
                while not (line := one.f.readline()).startswith("DONE"):
                    self.assertTrue(line and not line.startswith("FAIL"), line)

            def gone(one, within):
                end = time.time() + within
                while time.time() < end:
                    if not one.engines():
                        return True
                    time.sleep(0.05)
                return False

        with self.subTest("told to"):
            one = One()
            self.assertFalse(one.gone(1))
            one.say("REST 0.5")
            self.assertFalse(one.gone(0.3))
            self.assertTrue(one.gone(3))
            self.assertTrue(one.shelf.with_name(one.shelf.name + ".0").exists())  # It kept the chat.
            one.ask()  # The next question starts another one.
        with self.subTest("somebody comes back"):
            one = One()
            for line in ("WAKE", None):
                one.say("REST 0.6"), time.sleep(0.2)
                one.say(line) if line else one.ask()
                self.assertFalse(one.gone(1.5))
        with self.subTest("the app is looked at again"):
            one = One()
            one.say("REST 0.6"), time.sleep(0.2), one.say("REST 30")
            self.assertFalse(one.gone(1.5))
        with self.subTest("in the middle of an answer"):
            one = One()
            one.say(f"GEN 60 300 {ids}"), one.say("REST 0")
            while not (line := one.f.readline()).startswith("DONE"):
                self.assertTrue(line and not line.startswith("FAIL"), line)
            self.assertTrue(one.gone(3))
        with self.subTest("woken and never asked"):
            one = One("1", first=False)
            one.say("WAKE"), time.sleep(0.2), one.say("REST 0.2")
            self.assertFalse(one.gone(0.5))
            self.assertTrue(one.gone(4))
        with self.subTest("somebody comes back while it goes"):
            one = One()
            engine = one.engines()[0]
            os.kill(int(engine), signal.SIGSTOP)  # It cannot hear anything any more, and is not gone either.
            one.say("WAKE"), time.sleep(0.6)
            self.assertEqual(one.engines(), [engine])
            os.kill(int(engine), signal.SIGKILL), time.sleep(1.5)
            self.assertEqual(len(one.engines()), 1)
            self.assertNotEqual(one.engines(), [engine])
        with self.subTest("the app is gone"):
            one = One()
            one.f.close(), one.line.close()
            self.assertTrue(one.gone(4))
        with self.subTest("other apps need more"):
            one = One()
            told = one.shelf.with_name(one.shelf.name + ".room")
            self.assertFalse(told.exists())
            one.say("ROOM 3000"), time.sleep(0.3)
            self.assertEqual(told.read_text(), "3000")
            one.say("REST 0")
            self.assertTrue(one.gone(3))
            told.unlink(), one.ask()  # The next engine hears of it.
            self.assertEqual(told.read_text(), "3000")
        with self.subTest("memory is short"):
            one = One()
            one.shelf.with_name(one.shelf.name + ".short").touch()
            self.assertTrue(one.gone(4))

    def test_a_tool_call_closes_as_it_should(self):
        call, closed, slash, open_, shut, line, parameter, function = 248058, 248059, 510, 27, 29, 198, 15704, 1628

        def next_(ids, wanted):
            return self.code.next((ctypes.c_int * len(ids))(*ids), len(ids), wanted)

        one = [call, 5, 6, slash, parameter, shut, line]
        for wanted, right in ((slash, slash), (open_, open_), (77, slash), (closed, slash)):
            self.assertEqual(next_(one, wanted), right)
        self.assertEqual(next_([*one, open_], 88), parameter)
        end = [slash, function, shut, line, closed]
        for n, right in enumerate(end):
            self.assertEqual(next_([*one, *end[:n]], 2267 if n else 77), right)  # 2267 is `path`, as in </path>.
        self.assertEqual(next_([*one, *end], 77), 77)
        self.assertEqual(next_([5, 6, slash, parameter, shut, line], 77), 77)  # Not in a call.
        self.assertEqual(next_([call, 5, closed, slash, parameter, shut, line], 77), 77)
        for n in range(8):
            self.assertEqual(next_(one[:n] if n < 7 else [*one, open_, parameter], 77), 77)

    def test_words_that_stood_there_before_are_copied(self):
        def copied(ids, most=7):
            out = (ctypes.c_int * 8)()
            return list(out[: self.code.copied((ctypes.c_int * len(ids))(*ids), len(ids), most, out)])

        some = list(range(100, 130))
        self.assertEqual(copied([*some, 1, 2, *some[:12]]), some[12:19])  # Twelve are the same.
        self.assertEqual(copied([*some, 1, 2, *some[4:12]]), some[12:15])  # Eight are, and fewer words are likely right.
        self.assertEqual(copied([*some, 1, 2, *some[5:12]]), [])
        self.assertEqual(copied([*some, 1, 2, *some[:12]], 2), some[12:14])
        self.assertEqual(copied([*some[:12], 7, 8, 9, 3, *some[:12], 5, 6, 9, 3, *some[:12]])[:4], [5, 6, 9, 3])  # The later one.
        self.assertEqual(copied([*some, *some]), some[:7])  # It may go round once more.
        self.assertEqual(copied([4] * 20), [4])
        for n in range(9):
            self.assertEqual(copied(some[:n] if n else [1]), [])

    def test_a_reply_that_repeats_itself_is_noticed(self):
        def repeats(ids):
            return bool(self.code.repeats((ctypes.c_int * len(ids))(*ids), len(ids)))

        some = [i * i % 1009 for i in range(300)]
        self.assertTrue(repeats([1, 2, 3, *some * 4]))
        self.assertFalse(repeats([1, 2, 3, *some * 3]))
        self.assertTrue(repeats([1, 2, 3, *some[:34] * 6]))
        self.assertFalse(repeats([1, 2, 3, *some[:34] * 5]))
        self.assertFalse(repeats([*some[:8] * 70]))
        self.assertTrue(repeats([7] * 600))
        self.assertFalse(repeats([7] * 599))
        self.assertFalse(repeats([*some * 4, 1]))

    def test_the_protocol(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        threading.Thread(target=self.code.serve, args=(port, b"secret", 60), daemon=True).start()

        self.sockets = []

        def connect(secret):
            for _ in range(50):
                try:
                    one = socket.create_connection(("127.0.0.1", port), timeout=5)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            f = one.makefile("rw", newline="\n")
            self.sockets.append(one)
            self.addCleanup(one.close), self.addCleanup(f.close)
            f.write(f"ENGINE1 {secret}\n"), f.flush()
            return f, f.readline()

        def ask(f, line, stop=False):
            f.write(line + "\n"), f.flush()
            out = []
            while not out or not out[-1].startswith(("DONE", "FAIL")):
                out.append(f.readline())
                self.assertTrue(out[-1], "the connection ended")
                if stop and out[-1].startswith("WORDS"):
                    f.write("STOP\n"), f.flush()
                    stop = False
            return out

        self.assertEqual(connect("wrong")[1], "")
        first, hello = connect("secret")
        self.assertEqual(json.loads(hello.split(" ", 1)[1])["context"], 60000)
        ids = " ".join(str(7 * i % 1000) for i in range(400))
        one, two = ask(first, f"GEN 12 300 {ids}"), ask(first, f"GEN 12 300 {ids}")
        self.assertEqual(one[0], "READ 0 400\n")
        self.assertEqual(two[0], "READ 256 400\n")  # The shared part, in whole lots.
        self.assertEqual([x for x in one if x.startswith("WORDS")], [x for x in two if x.startswith("WORDS")])
        self.assertTrue(ask(first, f"GEN 50000 300 {ids}", stop=True)[-1].startswith(("DONE stopped", "DONE stop ")))
        self.assertTrue(ask(first, "GEN 5 0")[-1].startswith("FAIL"))
        second, hello = connect("secret")  # Both are served, in turn, and neither stops the other.
        self.assertTrue(hello.startswith("HELLO"))
        first.write(f"GEN 40 300 {ids}\n"), first.flush()
        second.write(f"GEN 5000 300 {ids}\nSTOP\n"), second.flush()
        lines = []
        while not lines or not lines[-1].startswith("DONE"):
            lines.append(first.readline())
        self.assertTrue(lines[-1].startswith(("DONE length", "DONE stop ")))
        self.assertTrue(ask(second, f"GEN 4 300 {ids}")[-1].startswith("DONE"))
        first.write(f"GEN 50000 300 {ids}\n"), first.flush(), first.readline()
        first.close(), self.sockets[1].close()  # The app is gone in the middle of an answer.
        self.assertTrue(ask(second, f"GEN 4 300 {ids}")[-1].startswith("DONE"))


if __name__ == "__main__":
    unittest.main()
