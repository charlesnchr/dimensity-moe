// What the CPU does of DeltaNet for prompt.h, on its matrix unit, SME2. It works on tiles of 16 x 16 floats and adds the
// product of a column and a row to one in a single instruction.
#pragma once
#include <arm_neon.h>
#include <arm_sme.h>
#include <cmath>
#include <cstring>
#include <sys/auxv.h>
#include <type_traits>

#define ON_TILES __attribute__((target("sme2")))
constexpr unsigned TILE = 16;

// Whether this processor has the unit with tiles of the size that the code below is written for.
ON_TILES static unsigned tile_size() { return unsigned(svcntsw()); }
static bool has_tiles() {
    static const bool yes = (getauxval(AT_HWCAP2) >> 37 & 1) && tile_size() == TILE;
    return yes;
}

// Turns a matrix of 32-bit entries, which here are pairs of 16-bit numbers. Rows of `from` lie `step` entries apart, those of
// `to` `out`. Both sizes are multiples of four.
static inline void turned(const uint32_t *from, size_t step, uint32_t *to, size_t out, unsigned rows, unsigned cols) {
    for (unsigned r = 0; r < rows; r += 4)
        for (unsigned c = 0; c < cols; c += 4) {
            const uint32_t *f = from + r * step + c;
            const uint32x4_t a = vld1q_u32(f), b = vld1q_u32(f + step), d = vld1q_u32(f + 2 * step), e = vld1q_u32(f + 3 * step);
            const uint64x2_t p = vreinterpretq_u64_u32(vtrn1q_u32(a, b)), q = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
            const uint64x2_t v = vreinterpretq_u64_u32(vtrn1q_u32(d, e)), w = vreinterpretq_u64_u32(vtrn2q_u32(d, e));
            uint32_t *t = to + c * out + r;
            vst1q_u32(t, vreinterpretq_u32_u64(vtrn1q_u64(p, v))), vst1q_u32(t + out, vreinterpretq_u32_u64(vtrn1q_u64(q, w)));
            vst1q_u32(t + 2 * out, vreinterpretq_u32_u64(vtrn2q_u64(p, v))), vst1q_u32(t + 3 * out, vreinterpretq_u32_u64(vtrn2q_u64(q, w)));
        }
}

constexpr unsigned WIDTH = 128, PAIRS = WIDTH / 2; // of a DeltaNet head

// What up to 128 tokens change for each other, once the NPU has read the state from before them. For one value head:
//   write[t] = beta[t] * (value[t] - left[..t] * seen[t] - sum over earlier e of left[e+1..t] * like[t][e] * write[e])
// and the same sum with the queries' rows, the token itself included, is what it reads. `seen` holds a row of 128 for each
// key and then for each query, and `like` the products of each of them with every key.
struct Lot {
    const __fp16 *seen, *like, *value;
    size_t step; // from one token's values to the next one's
    const float *left, *beta;
    unsigned count;
    float (*out)[WIDTH]; // [token, value]
    __fp16 *write;       // [token, value], times what is left of it after the last token
};
constexpr unsigned AT_ONCE = 128;

static void solve(const Lot &lot) {
    alignas(64) float write[AT_ONCE][WIDTH], rest[AT_ONCE];
    float all = 1;
    const auto wide = [](const __fp16 *p) { return vcvt_f32_f16(vld1_f16(p)); };
    for (unsigned t = 0; t < lot.count; ++t) {
        all *= lot.left[t];
        for (unsigned e = 0; e < t; ++e)
            rest[e] *= lot.left[t];
        rest[t] = 1;
        const __fp16 *key = lot.seen + t * WIDTH, *query = key + AT_ONCE * WIDTH, *to_key = lot.like + t * AT_ONCE, *to_query = to_key + AT_ONCE * AT_ONCE;
        const __fp16 *value = lot.value + t * lot.step;
        alignas(64) float a[WIDTH], b[WIDTH], k[AT_ONCE + 4], q[AT_ONCE + 4];
        for (unsigned j = 0; j < WIDTH; j += 4)
            vst1q_f32(a + j, vmulq_n_f32(wide(key + j), all)), vst1q_f32(b + j, vmulq_n_f32(wide(query + j), all));
        for (unsigned e = 0; e < t; e += 4)
            vst1q_f32(k + e, vmulq_f32(wide(to_key + e), vld1q_f32(rest + e))), vst1q_f32(q + e, vmulq_f32(wide(to_query + e), vld1q_f32(rest + e)));
        for (unsigned e = t; e < (t + 7) / 8 * 8; ++e)
            k[e] = q[e] = 0, std::memset(write[e], 0, sizeof write[e]);
        for (unsigned e = 0; e < t; e += 8) {
            const float32x4_t k0 = vld1q_f32(k + e), k1 = vld1q_f32(k + e + 4), q0 = vld1q_f32(q + e), q1 = vld1q_f32(q + e + 4);
            for (unsigned j = 0; j < WIDTH; j += 4) {
                const float32x4_t w0 = vld1q_f32(write[e] + j), w1 = vld1q_f32(write[e + 1] + j), w2 = vld1q_f32(write[e + 2] + j), w3 = vld1q_f32(write[e + 3] + j);
                const float32x4_t w4 = vld1q_f32(write[e + 4] + j), w5 = vld1q_f32(write[e + 5] + j), w6 = vld1q_f32(write[e + 6] + j), w7 = vld1q_f32(write[e + 7] + j);
                float32x4_t x = vld1q_f32(a + j), y = vld1q_f32(b + j);
                x = vfmaq_laneq_f32(x, w0, k0, 0), y = vfmaq_laneq_f32(y, w0, q0, 0), x = vfmaq_laneq_f32(x, w1, k0, 1), y = vfmaq_laneq_f32(y, w1, q0, 1);
                x = vfmaq_laneq_f32(x, w2, k0, 2), y = vfmaq_laneq_f32(y, w2, q0, 2), x = vfmaq_laneq_f32(x, w3, k0, 3), y = vfmaq_laneq_f32(y, w3, q0, 3);
                x = vfmaq_laneq_f32(x, w4, k1, 0), y = vfmaq_laneq_f32(y, w4, q1, 0), x = vfmaq_laneq_f32(x, w5, k1, 1), y = vfmaq_laneq_f32(y, w5, q1, 1);
                x = vfmaq_laneq_f32(x, w6, k1, 2), y = vfmaq_laneq_f32(y, w6, q1, 2), x = vfmaq_laneq_f32(x, w7, k1, 3), y = vfmaq_laneq_f32(y, w7, q1, 3);
                vst1q_f32(a + j, x), vst1q_f32(b + j, y);
            }
        }
        const float own = to_query[t], beta = lot.beta[t];
        for (unsigned j = 0; j < WIDTH; j += 4) {
            const float32x4_t u = vmulq_n_f32(vsubq_f32(wide(value + j), vld1q_f32(a + j)), beta);
            vst1q_f32(write[t] + j, u), vst1q_f32(lot.out[t] + j, vfmaq_n_f32(vld1q_f32(b + j), u, own));
        }
    }
    for (unsigned t = 0; t < AT_ONCE; ++t)
        for (unsigned j = 0; j < WIDTH; j += 8)
            vst1q_f16(lot.write + t * WIDTH + j, t < lot.count ? vcvt_high_f16_f32(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(write[t] + j), rest[t])), vmulq_n_f32(vld1q_f32(write[t] + j + 4), rest[t])) : vdupq_n_f16(0));
}

// How much each earlier token changes what a token's key and query read, as the unit takes it. [block of 16 that reads, two
// tokens that write, the one that reads, which of the two]
struct Between {
    alignas(64) __fp16 key[AT_ONCE / TILE][PAIRS][TILE][2], query[AT_ONCE / TILE][PAIRS][TILE][2];
    alignas(64) __fp16 value[AT_ONCE][WIDTH]; // times beta
    float state[AT_ONCE], later[AT_ONCE];        // What is left of the state at each token, and of its own write after the last one.
    void load(const Lot &lot) {
        alignas(64) float rest[AT_ONCE] = {};
        alignas(64) __fp16 k[4][AT_ONCE], q[4][AT_ONCE];
        float all = 1;
        const unsigned end = (lot.count + TILE - 1) / TILE * TILE;
        for (unsigned t = 0; t < end; ++t) {
            const bool real = t < lot.count;
            if (real) {
                all *= lot.left[t];
                for (unsigned e = 0; e < t; e += 4)
                    vst1q_f32(rest + e, vmulq_n_f32(vld1q_f32(rest + e), lot.left[t]));
                rest[t] = 1;
            }
            state[t] = real ? all : 0;
            const __fp16 *to_key = lot.like + t * AT_ONCE, *to_query = to_key + AT_ONCE * AT_ONCE;
            for (unsigned e = 0; e < end; e += 8) { // Later tokens have a rest of 0.
                const float16x8_t r = real ? vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(rest + e)), vld1q_f32(rest + e + 4)) : vdupq_n_f16(0);
                vst1q_f16(k[t % 4] + e, vmulq_f16(vld1q_f16(to_key + e), r)), vst1q_f16(q[t % 4] + e, vmulq_f16(vld1q_f16(to_query + e), r));
            }
            if (real)
                for (unsigned j = 0; j < WIDTH; j += 8)
                    vst1q_f16(value[t] + j, vmulq_n_f16(vld1q_f16(lot.value + t * lot.step + j), __fp16(lot.beta[t])));
            if (t % 4 == 3) {
                const unsigned block = t / TILE, pairs = (block + 1) * TILE / 2;
                turned(reinterpret_cast<const uint32_t *>(k[0]), PAIRS, reinterpret_cast<uint32_t *>(key[block][0][t % TILE - 3]), TILE, 4, pairs);
                turned(reinterpret_cast<const uint32_t *>(q[0]), PAIRS, reinterpret_cast<uint32_t *>(query[block][0][t % TILE - 3]), TILE, 4, pairs);
            }
        }
        std::memcpy(later, rest, sizeof later);
    }
};
// Rows `r` to `r + 3` of a tile from halves, each times a factor of its own.
#define ROWS_IN(tile, r, a, b, c, d) svwrite_hor_za32_f32_vg4(tile, r, svcreate4(a, b, c, d))
#define LOW(v) svcvt_f32_x(all, svreinterpret_f16(svunpklo(svreinterpret_u16(v))))
#define HIGH(v) svcvt_f32_x(all, svreinterpret_f16(svunpkhi(svreinterpret_u16(v))))
template <int WHICH> ON_TILES static inline void seen_in(const __fp16 *from, const float *factor) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32(), both = svptrue_b16();
    for (unsigned r = 0; r < TILE; r += 4) { // 32 values of a row, for this tile and the next.
        const svfloat16_t a = svld1(both, from + r * WIDTH), b = svld1(both, from + (r + 1) * WIDTH), c = svld1(both, from + (r + 2) * WIDTH), d = svld1(both, from + (r + 3) * WIDTH);
        const svfloat32_t f = svld1rq(all, factor + r);
        ROWS_IN(WHICH, r, svmul_lane(LOW(a), f, 0), svmul_lane(LOW(b), f, 1), svmul_lane(LOW(c), f, 2), svmul_lane(LOW(d), f, 3));
        ROWS_IN(WHICH + 1, r, svmul_lane(HIGH(a), f, 0), svmul_lane(HIGH(b), f, 1), svmul_lane(HIGH(c), f, 2), svmul_lane(HIGH(d), f, 3));
    }
}
// The same on the matrix unit. 16 tokens at a time are a block, and 64 of the values. Those of earlier blocks change what the
// keys read in one go, two of them in an instruction. Then the block's tokens follow one by one. What the queries read
// comes last, when all writes are known.
ON_TILES __arm_locally_streaming __arm_new("za") static void solve_on_tiles(const Lot &lot, const Between &between) {
    constexpr unsigned T = TILE;
    const svbool_t all = svptrue_b32(), both = svptrue_b16();
    const svcount_t four = svptrue_c32();
    const unsigned blocks = (lot.count + T - 1) / T;
    alignas(64) __fp16 write[PAIRS][4][T][2]; // [two tokens, 16 values, value, which of them]
    alignas(64) float change[T][4 * T];
    for (unsigned j = 0; j < WIDTH; j += 4 * T)
        for (unsigned g = 0; g < blocks; ++g) {
            const unsigned n = lot.count - g * T < T ? lot.count - g * T : T;
            const __fp16 *seen = lot.seen + g * T * WIDTH + j;
            const auto &key = between.key[g], &query = between.query[g];
            seen_in<0>(seen, between.state + g * T), seen_in<2>(seen + 2 * T, between.state + g * T);
            for (unsigned p = 0; p < g * T / 2; ++p) {
                const svfloat16_t k = svld1(both, key[p][0]);
                const svfloat16x4_t w = svld1_x4(svptrue_c16(), write[p][0][0]);
                svmopa_za32_m(0, both, both, k, svget4(w, 0)), svmopa_za32_m(1, both, both, k, svget4(w, 1));
                svmopa_za32_m(2, both, both, k, svget4(w, 2)), svmopa_za32_m(3, both, both, k, svget4(w, 3));
            }
            for (unsigned t = 0; t < n; ++t) {
                const svfloat16x2_t v = svld1_x2(svptrue_c16(), between.value[g * T + t] + j);
                const float b = lot.beta[g * T + t];
                const svfloat16_t pair = svld1(both, key[(g * T + t) / 2][0]);
                const svfloat32_t x = t % 2 ? svcvtlt_f32_x(all, pair) : svcvt_f32_x(all, pair); // This token's part for all that follow.
                const svfloat32_t u0 = svmls_x(all, LOW(svget2(v, 0)), svread_hor_za32_f32_m(svundef_f32(), all, 0, t), b);
                const svfloat32_t u1 = svmls_x(all, HIGH(svget2(v, 0)), svread_hor_za32_f32_m(svundef_f32(), all, 1, t), b);
                const svfloat32_t u2 = svmls_x(all, LOW(svget2(v, 1)), svread_hor_za32_f32_m(svundef_f32(), all, 2, t), b);
                const svfloat32_t u3 = svmls_x(all, HIGH(svget2(v, 1)), svread_hor_za32_f32_m(svundef_f32(), all, 3, t), b);
                svmopa_za32_m(0, all, all, x, u0), svmopa_za32_m(1, all, all, x, u1), svmopa_za32_m(2, all, all, x, u2), svmopa_za32_m(3, all, all, x, u3);
                svst1(four, change[t], svcreate4(u0, u1, u2, u3));
            }
            for (unsigned t = n; t < T; ++t)
                svst1(four, change[t], svcreate4(svdup_f32(0), svdup_f32(0), svdup_f32(0), svdup_f32(0)));
            for (unsigned t = 0; t < T; t += 2) {
                const svfloat32x4_t a = svld1_x4(four, change[t]), b = svld1_x4(four, change[t + 1]);
                svst1(svptrue_c16(), write[(g * T + t) / 2][0][0], svcreate4(svcvtn_f16(svcreate2(svget4(a, 0), svget4(b, 0))), svcvtn_f16(svcreate2(svget4(a, 1), svget4(b, 1))),
                                                                             svcvtn_f16(svcreate2(svget4(a, 2), svget4(b, 2))), svcvtn_f16(svcreate2(svget4(a, 3), svget4(b, 3)))));
            }
            for (unsigned t = 0; t < n; ++t) { // For the state, as much as is left of it after the last token.
                const svfloat32x4_t a = svld1_x4(four, change[t]);
                const float f = between.later[g * T + t];
                svst1(svptrue_c16(), lot.write + (g * T + t) * WIDTH + j,
                      svcreate2(svcvt_f16(svcreate2(svmul_x(all, svget4(a, 0), f), svmul_x(all, svget4(a, 1), f))), svcvt_f16(svcreate2(svmul_x(all, svget4(a, 2), f), svmul_x(all, svget4(a, 3), f)))));
            }
            seen += AT_ONCE * WIDTH;
            seen_in<0>(seen, between.state + g * T), seen_in<2>(seen + 2 * T, between.state + g * T);
            for (unsigned p = 0; p < (g + 1) * T / 2; ++p) {
                const svfloat16_t q = svld1(both, query[p][0]);
                const svfloat16x4_t w = svld1_x4(svptrue_c16(), write[p][0][0]);
                svmopa_za32_m(0, both, both, q, svget4(w, 0)), svmopa_za32_m(1, both, both, q, svget4(w, 1));
                svmopa_za32_m(2, both, both, q, svget4(w, 2)), svmopa_za32_m(3, both, both, q, svget4(w, 3));
            }
            for (unsigned r = 0; r < n; ++r)
                svst1(four, lot.out[g * T + r] + j, svcreate4(svread_hor_za32_f32_m(svundef_f32(), all, 0, r), svread_hor_za32_f32_m(svundef_f32(), all, 1, r), svread_hor_za32_f32_m(svundef_f32(), all, 2, r),
                                                              svread_hor_za32_f32_m(svundef_f32(), all, 3, r)));
        }
    for (unsigned t = lot.count; t < AT_ONCE; ++t)
        for (unsigned j = 0; j < WIDTH; j += 2 * T)
            svst1(both, lot.write + t * WIDTH + j, svdup_f16(0));
}
