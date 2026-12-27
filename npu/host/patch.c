// What to change in one file to get another, for sending new versions of large files over a slow link.
// The result is a list of {u64 from, u64 size}. `from` is a place in the old file, or -1 when `size` new bytes follow.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { BLOCK = 32, SLOTS = 1 << 22 };
static uint64_t mark(const uint8_t *p) {
    uint64_t v[4];
    memcpy(v, p, BLOCK);
    uint64_t h = v[0];
    for (int i = 1; i < 4; ++i)
        h = (h ^ h >> 29) * 0x9E3779B97F4A7C15u + v[i];
    return (h ^ h >> 32) * 0x9E3779B97F4A7C15u >> 42;
}

static int64_t put(uint8_t *out, int64_t at, uint64_t from, uint64_t size, const uint8_t *data) {
    memcpy(out + at, &from, 8), memcpy(out + at + 8, &size, 8), at += 16;
    if (data)
        memcpy(out + at, data, size), at += size;
    return at;
}

// `out` needs room for the new file and 16 bytes more. Returns the size of the patch.
int64_t difference(const uint8_t *old, int64_t had, const uint8_t *new, int64_t size, uint8_t *out) {
    int64_t *slots = malloc(SLOTS * sizeof *slots), at = 0, plain = 0, i = 0;
    memset(slots, -1, SLOTS * sizeof *slots);
    for (int64_t j = had / BLOCK * BLOCK - BLOCK; j >= 0; j -= BLOCK)
        slots[mark(old + j)] = j;
    while (i + BLOCK <= size) {
        int64_t j = slots[mark(new + i)], n = 0;
        if (j < 0 || memcmp(old + j, new + i, BLOCK)) {
            ++i;
            continue;
        }
        while (i > plain && j > 0 && old[j - 1] == new[i - 1])
            --i, --j;
        while (i + n < size && j + n < had && old[j + n] == new[i + n])
            ++n;
        if (n >= 64) {
            if (i > plain)
                at = put(out, at, -1, i - plain, new + plain);
            at = put(out, at, j, n, 0), plain = i + n;
        }
        i += n;
    }
    if (size > plain)
        at = put(out, at, -1, size - plain, new + plain);
    free(slots);
    return at;
}
