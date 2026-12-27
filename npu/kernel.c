// Our own code for the vector unit. kernel.py compiles it and puts it in a loadable file. Every kernel
// shares one signature: two word buffers, two index buffers and five integers.
#include "mvpu.h"

// The scalar and vector halves share local memory. The vector half needs its address as a constant, so a
// kernel keeps an array on the stack, uses the part from SCRATCH on, and stops if the array lies elsewhere.
#define SCRATCH 0x19243980u
#define TAKE_SCRATCH                                                                               \
    volatile u32 room[352], *s = (volatile u32 *)SCRATCH;                                          \
    if ((u32)room > SCRATCH || (u32)(room + 352) < SCRATCH + 896) {                                \
        out[0] = (u32)room;                                                                        \
        return;                                                                                    \
    }
#define FENCE __asm__ volatile("fence")
#define KERNEL(name)                                                                               \
    void name(const volatile u32 *a, const volatile int *pick, const volatile int *extra,          \
              volatile u32 *out, int n, int words, int p2, int p3, int p4)

// out[i] = a[pick[i]] * 3 + (i ^ 7), so the result depends on data, on run-time indices and on
// position.
KERNEL(mix) {
    for (int i = 0; i < n; ++i)
        out[i] = a[pick[i]] * 3 + (u32)(i ^ 7);
}

// out = 3 * a + 1000 on 16-bit lanes, 64 at a time, for n vectors of 128 bytes.
KERNEL(lanes) {
    TAKE_SCRATCH;
    s[0] = (u32)a, s[1] = (u32)out;
    FENCE;
    U_SET(1, SCRATCH);
    U_SET(4, 128);
    U_LOAD(2, 1, 0);
    U_LOAD(3, 1, 1);
    V_SET16(1, 1000);
    for (int i = 0; i < n; ++i) {
        V_LOAD_STEP(0, 2, 4);
        V_ADD16(2, 0, 1);
        V_ADD16(2, 2, 0);
        V_ADD16(2, 2, 0);
        V_STORE_STEP(2, 3, 4);
    }
}

// Copy 12 blocks of `words` words, chosen by run-time index, on the unit's copy engine. A last small copy
// raises a flag in local memory.
static inline __attribute__((always_inline)) void copy_chosen(const volatile u32 *a, const volatile int *pick,
                                                              volatile u32 *out, int words, volatile u32 *s) {
    volatile u32 *copies = s + 16;
    s[1] = 0x600d600d, s[2] = 0;
    for (int k = 0; k < 12; ++k)
        copy_describe(copies + 16 * k, (u32)(a + (u32)pick[k] * (u32)words),
                      (u32)(out + (u32)k * (u32)words), (u32)words * 4, 1, (u32)words * 4);
    copy_describe(copies + 16 * 12, (u32)(s + 1), (u32)(s + 2), 4, 1, 4);
    FENCE;
    U_SET(1, SCRATCH + 64);
    COPY_START(1, 13);
    while (s[2] != 0x600d600d) {
    }
}
KERNEL(select) {
    TAKE_SCRATCH;
    copy_chosen(a, pick, out, words, s);
}

// The same copy for Neuron's fast launch. selection.cpp puts this function in place of the code that Neuron
// loaded for an ARGMAX, so it gets that kernel's arguments: data, five integers and the result. Code can be
// run but not read as data, so the CPU patches the indices into the constants of twelve `lui` instructions,
// which put their constant in the upper 20 bits. Blocks are 1.5 MiB.
#define PATCHED(k)                                                                                 \
    do {                                                                                           \
        u32 value;                                                                                 \
        __asm__ volatile("lui %0, 0x7ab1e" : "=r"(value));                                         \
        s[3 + (k)] = value >> 12;                                                                  \
    } while (0)
void graft(const volatile u32 *a, int n0, int n1, int n2, int n3, int n4, volatile u32 *out) {
    TAKE_SCRATCH;
    PATCHED(0);
    PATCHED(1);
    PATCHED(2);
    PATCHED(3);
    PATCHED(4);
    PATCHED(5);
    PATCHED(6);
    PATCHED(7);
    PATCHED(8);
    PATCHED(9);
    PATCHED(10);
    PATCHED(11);
    copy_chosen(a, (const volatile int *)(s + 3), out, (1536 << 10) / 4, s);
}

// Point the matrix unit at n experts chosen by run-time index. `out` is its live command list and
// `extra` holds the position of each weight address in it, three per expert. Addresses count
// 32-byte units: p3 is the bank, `words` one expert and p2 one matrix. p4 is the bank's length.
KERNEL(steer) {
    for (int k = 0; k < n; ++k) {
        int expert = pick[k];
        if (expert < 0 || expert >= p4)
            continue;
        for (int j = 0; j < 3; ++j)
            out[extra[3 * k + j]] = (u32)p3 + (u32)expert * (u32)words + (u32)(j * p2);
    }
}
