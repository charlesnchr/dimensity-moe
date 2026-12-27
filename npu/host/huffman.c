// The slow loops of huffman.py. That file describes the format, and its Python versions are what these are tested against.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned __int128 u128;
enum { STREAMS = 8, LANES = 16, PIECE = 124 };

// One round of `fit`: the integers for the present scales, then the best scales for them and a histogram. `best` maps a
// ratio in steps of 1/256 from -(top + 1) to an integer.
void assign(const float *w, int rows, int cols, float *scale, const int8_t *best, int top, int escape, int8_t *q, int64_t *count) {
    const float edge = top + 0.5f;
    memset(count, 0, (2 * top + 2) * sizeof *count);
    for (int r = 0; r < rows; ++r, w += cols, q += cols) {
        const float s = scale[r];
        for (int c = 0; c < cols; ++c) {
            const float ratio = w[c] / s, near = fminf(fmaxf(ratio, -edge), edge);
            q[c] = best[(int)(near * 256 + 256 * (top + 1) + 0.5f)];
            if (escape && fabsf(ratio) > edge)
                q[c] = (int8_t)fminf(fmaxf(rintf(ratio), -127), 127);
        }
        float wq = 0;
        int64_t qq = 0;
        for (int c = 0; c < cols; ++c)
            wq += w[c] * q[c], qq += q[c] * q[c];
        for (int c = 0; c < cols; ++c)
            ++count[abs(q[c]) <= top ? q[c] + top : 2 * top + 1];
        scale[r] = fmaxf(wq / (qq > 1 ? qq : 1), 1e-12f);
    }
}

// Returns the bytes written to `out`, and where each stream starts, with the end last. `size` and `code` are by value & 255.
// A lane ends with its first `again` codes. A tile is `tile` columns wide.
int64_t encode(const int8_t *q, int rows, int cols, const uint8_t *size, const uint16_t *code, int again, int tile, uint8_t *out, int64_t *starts) {
    const int n = rows / 16 * 2 * (cols / 16) + again;
    uint16_t turned[256]; // The highest bit of a code comes first.
    for (int v = 0; v < 256; ++v) {
        turned[v] = 0;
        for (int b = 0; b < size[v]; ++b)
            turned[v] |= (code[v] >> (size[v] - 1 - b) & 1) << b;
    }
    const int most = (n * 16 + PIECE - 1) / PIECE + 1;
    u128 *word = malloc(sizeof *word * LANES * most);
    int *due = malloc(sizeof *due * LANES * (most + 1));
    uint8_t *lane = malloc(LANES * (size_t)n), *to = out;
    for (int s = 0; s < STREAMS; ++s) {
        starts[s] = to - out;
        int at = 0, pieces[LANES], next[LANES];
        for (int r = 2 * s; r < rows; r += 16)
            for (int c = 0; c < cols; c += tile)
                for (int two = 0; two < 2; ++two)
                    for (int four = 0; four < tile; four += 16, ++at)
                        for (int k = 0; k < LANES; ++k)
                            lane[k * (size_t)n + at] = q[(size_t)(r + two) * cols + c + four + k];
        for (int k = 0; k < LANES; ++k) {
            uint8_t *v = lane + k * (size_t)n;
            memcpy(v + at, v, again);
            u128 now = 0, *w = word + k * most;
            int fill = 0, p = 0, *d = due + k * (most + 1);
            d[0] = -1;
            for (int i = 0; i < n; ++i) {
                now |= (u128)turned[v[i]] << fill, fill += size[v[i]];
                if (fill >= PIECE) { // The next piece is due at the weight that uses the last bit of this one.
                    const int left = fill - PIECE;
                    w[p++] = (now & (((u128)1 << PIECE) - 1)) << 4 | k;
                    now = left ? turned[v[i]] >> (size[v[i]] - left) : 0, fill = left, d[p] = i;
                }
            }
            if (fill)
                w[p++] = now << 4 | k;
            pieces[k] = p, next[k] = 0;
        }
        for (;;) {
            int first = -1;
            for (int k = 0; k < LANES; ++k)
                if (next[k] < pieces[k] && (first < 0 || due[k * (most + 1) + next[k]] < due[first * (most + 1) + next[first]]))
                    first = k;
            if (first < 0)
                break;
            memcpy(to, &word[first * most + next[first]++], 16), to += 16;
        }
        const int pad = (to - out - starts[s]) % 32;
        memset(to, 0, pad), to += pad;
    }
    starts[STREAMS] = to - out;
    free(word), free(due), free(lane);
    return to - out;
}
