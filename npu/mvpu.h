// Vector instructions for the MVPU 3.0, written as raw words because no public assembler knows them.
//
// A packet is a 16-bit header that names the slot, then one 32-bit instruction. The scalar core is plain
// RISC-V and passes packets on to the vector unit in order. Vector registers v0 to v23 hold 128 bytes.
// Uniform registers u0 to u31 hold one word each and serve as addresses. Loads and stores reach both
// local memory (0x1924....) and buffers in main memory, and need only 2-byte alignment.
//
// Bits 25 and 26 are the predicate, 3 meaning always. Offsets count 2-byte elements, steps count bytes.
typedef unsigned int u32;

#define PACKET(slot, word) __asm__ volatile(".half " #slot "\n.word %0" ::"i"(word) : "memory")
#define SLOT0(word) PACKET(0x011f, word)
#define SLOT1(word) PACKET(0x041f, word)
#define SLOT3(word) PACKET(0x101f, word)

// u[r] = a constant, in two halves
#define U_SET(r, value)                                                                            \
    do {                                                                                           \
        SLOT0(0xd6000000u | (r) << 19 | ((u32)(value) & 0xffff));                                  \
        SLOT0(0xd6020000u | (r) << 19 | ((u32)(value) >> 16));                                     \
    } while (0)
// u[r] <-> word `slot` after the local memory address in u[base]
#define U_LOAD(r, base, slot) SLOT3(0xf7000040u | (r) << 19 | (slot) << 7 | (base))
#define U_STORE(r, base, slot) SLOT3(0xf7040040u | (r) << 19 | (slot) << 7 | (base))
// All 64 lanes of 16 bits
#define V_SET16(d, value) SLOT0(0x07600000u | (d) << 16 | (value))
#define V_ADD16(d, x, y) SLOT0(0x1e000000u | (d) << 16 | (y) << 8 | (x))
// 128 bytes at u[base] + 2 * offset
#define V_LOAD(v, base, offset) SLOT1(0x97400000u | (v) << 17 | (offset) << 7 | (base))
#define V_STORE(v, base, offset) SLOT3(0x2f400000u | (v) << 17 | (offset) << 7 | (base))
// 128 bytes at u[base], then u[base] += u[step]
#define V_LOAD_STEP(v, base, step) SLOT1(0x96400040u | (v) << 17 | (step) << 7 | (base))
#define V_STORE_STEP(v, base, step) SLOT3(0x2e400040u | (v) << 17 | (step) << 7 | (base))
// Start `count` copies. u[r] holds the address of 64-byte descriptors in local memory.
#define COPY_START(r, count) SLOT3(0xff820000u | (count) << 7 | (r))

// A descriptor for the unit's copy engine, moving `rows` rows of `bytes` bytes. Addresses may be in main or
// local memory. The layout was read from local memory after running MediaTek's SLICE kernel on known sizes.
static inline __attribute__((always_inline)) void copy_describe(volatile u32 *d, u32 from, u32 to,
                                                                u32 bytes, u32 rows, u32 pitch) {
    d[0] = 0x00500380;
    d[1] = from, d[2] = to;
    d[3] = 1u << 24 | bytes, d[4] = 1u << 24 | rows;
    d[5] = 0, d[6] = 0;
    d[7] = pitch, d[8] = 1, d[9] = 1;
    d[10] = bytes, d[11] = 0x78000001, d[12] = 1;
    d[13] = 0, d[14] = 0, d[15] = 0;
}
