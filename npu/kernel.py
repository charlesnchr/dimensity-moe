"""Build our own kernels for the vector unit with stock clang.

The vector unit's control core runs standard RISC-V (rv32imafc). Its kernels are ELF files
that hold start-up code, a `kernel_entry` function and a plain-text C signature. This takes
such a file from the phone's own operator library, keeps the start-up code as opaque bytes,
and replaces the whole of `kernel_entry` with a function from kernel.c.

Only headers, section sizes, symbol names and the signature are read. No MediaTek
instructions are decoded.
"""

import re
import struct
import subprocess
import sys
from pathlib import Path

LIBRARY = Path("build/npu/lib/libmvpuop30_mtk_nn.mtk.so")
SIGNATURE = "u32p,s32p,s32p,u32p,s32,s32,s32,s32,s32"
ARGMAX = "u8p,s32,s32,s32,s32,s32,s32p"
FLAGS = (
    "--target=riscv32-unknown-elf -march=rv32imafc -mabi=ilp32 -mcmodel=medany -O2 "
    "-ffreestanding -fno-builtin -fno-jump-tables -fno-unwind-tables -fno-asynchronous-unwind-tables "
    "-fomit-frame-pointer -ffunction-sections -mno-relax"
).split()


def sections(d, at=0):
    """Return ({name: (offset, size)}, end of file) for a 32-bit ELF at `at`."""
    if (
        d[at : at + 5] != b"\x7fELF\x01"
        or struct.unpack_from("<H", d, at + 18)[0] != 243
    ):
        raise ValueError("Expected a 32-bit RISC-V ELF file")
    table = struct.unpack_from("<I", d, at + 32)[0]
    step, count, names = struct.unpack_from("<HHH", d, at + 46)
    rows = [struct.unpack_from("<10I", d, at + table + i * step) for i in range(count)]
    base = at + rows[names][4]
    out = {}
    for row in rows:
        first = base + row[0]
        out[d[first : d.index(b"\0", first)].decode()] = at + row[4], row[5]
    return out, table + step * count


def functions(d, found):
    """Return {name: (address, size)} for the functions in a symbol table."""
    (at, size), (text, _) = found[".symtab"], found[".strtab"]
    out = {}
    for o in range(at, at + size, 16):
        name, value, length, info, _, _ = struct.unpack_from("<IIIBBH", d, o)
        if info & 15 == 2:
            first = text + name
            out[d[first : d.index(b"\0", first)].decode()] = value, length
    return out


def host(library=LIBRARY, signature=SIGNATURE):
    """Find an embedded kernel file with the wanted signature."""
    d = Path(library).read_bytes()
    for m in list(re.finditer(b"\x7fELF\x01", d)):
        try:
            found, size = sections(d, m.start())
        except (ValueError, struct.error):
            continue
        at, n = found.get(".mvpu.kernel.info", (0, 0))
        if d[at : at + n].rstrip(b"\0").decode() == signature:
            return d[m.start() : m.start() + size]
    raise LookupError(f"No kernel with signature {signature}")


def entry(signature=ARGMAX):
    """Return the bytes of a MediaTek kernel's `kernel_entry`, to recognise it in memory."""
    d = host(signature=signature)
    found, _ = sections(d)
    address, size = functions(d, found)["kernel_entry"]
    at = found[".text"][0] + address
    return d[at : at + size]


def compile_c(clang, name, source="npu/kernel.c", work="build/npu/kernel"):
    """Compile one function and return its machine code, refusing anything that needs linking."""
    Path(work).mkdir(parents=True, exist_ok=True)
    out = Path(work) / f"{name}.o"
    subprocess.run([str(clang), *FLAGS, "-c", source, "-o", str(out)], check=True)
    d = out.read_bytes()
    found, _ = sections(d)
    if f".rela.text.{name}" in found:
        raise ValueError(f"{name} refers to other code or data")
    at, size = found[f".text.{name}"]
    return d[at : at + size]


def build(clang, name):
    """Return a loadable kernel file whose `kernel_entry` is our function."""
    d = bytearray(host())
    found, _ = sections(d)
    code = compile_c(clang, name)
    address, room = functions(d, found)["kernel_entry"]
    if len(code) > room:
        raise ValueError(f"{name} needs {len(code)} bytes and only {room} are free")
    at = found[".text"][0] + address
    d[at : at + room] = code.ljust(
        room, b"\0"
    )  # Zero is an illegal instruction in RISC-V.
    return bytes(d)


if __name__ == "__main__":
    for kernel in sys.argv[2:]:
        blob = build(sys.argv[1], kernel)
        Path(f"build/npu/kernel/{kernel}.elf").write_bytes(blob)
        print(
            kernel,
            len(compile_c(sys.argv[1], kernel)),
            "bytes of our code in",
            len(blob),
        )
