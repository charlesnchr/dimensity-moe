// Which earlier tokens a token of a long text looks at, as Qwen4 chooses them.
//
// The tokens of a text stand in groups of four. Each attention layer keeps a short key for every whole group, and each new
// token has four short queries. A group's score is the sum of what each query finds in its key, without the negative ones.
// The token looks at the 512 groups with the best scores, and always at the tokens behind the last whole group. Up to 2,048
// tokens that is everything.
//
// Eight tokens in a row want 2,900 of 4,600 tokens together or 4,900 of 9,800, and the next one hardly any new ones. So
// `Places` keeps the groups that were wanted last where the networks for replies see them, and a mask tells each token which
// are its own.
#pragma once
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct Sights {
    using u32 = uint32_t;
    static constexpr u32 GROUP = 4, CHOSEN = 512, QUERIES = 4, SHORT = 128, TURNED = 64;
    const __fp16 *query_gain = nullptr, *key_gain = nullptr; // SHORT each.
    std::vector<__fp16> keys;                                // SHORT for each whole group, turned by the place of its first token.
    u32 count = 0;                                           // Tokens so far.
    std::array<float, SHORT> open{};                         // The sum of the keys of those behind the last whole group.

    void reset(u32 most) { keys.resize(size_t(most / GROUP + 1) * SHORT), count = 0, open = {}; }

    // To unit length times the gain, and turned by a place in the text.
    static void turned(const float *from, const __fp16 *gain, u32 place, __fp16 *to) {
        static const auto speed = [] {
            std::array<double, TURNED / 2> a;
            for (u32 i = 0; i < TURNED / 2; ++i)
                a[i] = std::pow(1e7, -double(i) / (TURNED / 2));
            return a;
        }();
        float sum = 1e-6f * SHORT, x[SHORT];
        for (u32 i = 0; i < SHORT; ++i)
            sum += from[i] * from[i];
        const float f = std::sqrt(SHORT / sum);
        for (u32 i = 0; i < SHORT; ++i)
            x[i] = from[i] * f * float(gain[i]);
        for (u32 i = 0; i < TURNED / 2; ++i) {
            const float c = std::cos(place * speed[i]), s = std::sin(place * speed[i]), a = x[i], b = x[i + TURNED / 2];
            x[i] = a * c - b * s, x[i + TURNED / 2] = a * s + b * c;
        }
        for (u32 i = 0; i < SHORT; ++i)
            to[i] = __fp16(x[i]);
    }
    // Work out the keys of the groups that `n` new tokens complete. `asked` has QUERIES + 1 rows for each token, the queries and
    // then the key. Nothing else changes, so it does not matter if some of the tokens are given up later.
    void extend(const __fp16 *asked, u32 n) {
        std::array<float, SHORT> sum = open;
        for (u32 t = 0; t < n; ++t)
            if (add(sum, asked + (t * (QUERIES + 1) + QUERIES) * SHORT); (count + t + 1) % GROUP == 0) {
                const u32 g = (count + t) / GROUP;
                turned(sum.data(), key_gain, g * GROUP, &keys[size_t(g) * SHORT]), sum = {};
            }
    }
    // The first `n` of them stay.
    void commit(const __fp16 *asked, u32 n) {
        for (u32 t = 0; t < n; ++t)
            if (add(open, asked + (t * (QUERIES + 1) + QUERIES) * SHORT); ++count % GROUP == 0)
                open = {};
    }
    static void add(std::array<float, SHORT> &sum, const __fp16 *key) {
        for (u32 i = 0; i < SHORT; ++i)
            sum[i] += float(key[i]) / GROUP;
    }
    // What the token at `place` looks at: seen[g] is 1 for each whole group that it chooses, and `margin` how much better than
    // the first one that it does not. Returns how many whole groups there are for it.
    u32 choose(const __fp16 *asked, u32 place, uint8_t *seen, float *margin = nullptr) const {
        const u32 groups = (place + 1) / GROUP;
        if (groups <= CHOSEN) {
            std::fill(seen, seen + groups, 1);
            if (margin)
                std::fill(margin, margin + groups, INFINITY);
            return groups;
        }
        alignas(64) __fp16 query[QUERIES * SHORT];
        for (u32 h = 0; h < QUERIES; ++h) {
            float x[SHORT];
            for (u32 i = 0; i < SHORT; ++i)
                x[i] = asked[h * SHORT + i];
            turned(x, query_gain, place, query + h * SHORT);
        }
        thread_local std::vector<float> score, order;
        score.resize(groups);
        for (u32 g = 0; g < groups; ++g)
            score[g] = found(query, &keys[size_t(g) * SHORT]);
        order = score;
        std::nth_element(order.begin(), order.begin() + CHOSEN - 1, order.end(), std::greater<float>());
        const float least = order[CHOSEN - 1];
        u32 ties = CHOSEN;
        for (u32 g = 0; g < groups; ++g)
            ties -= seen[g] = score[g] > least;
        for (u32 g = groups; g-- > 0 && ties;) // Of equal ones the latest.
            if (score[g] == least)
                seen[g] = 1, --ties;
        for (u32 g = 0; g < groups && margin; ++g)
            margin[g] = score[g] - least;
        return groups;
    }
#ifdef __ARM_NEON
    static float found(const __fp16 *query, const __fp16 *key) {
        float16x8_t sum[QUERIES][2];
        for (u32 h = 0; h < QUERIES; ++h)
            sum[h][0] = sum[h][1] = vdupq_n_f16(0);
        for (u32 i = 0; i < SHORT; i += 16) {
            const float16x8_t a = vld1q_f16(key + i), b = vld1q_f16(key + i + 8);
            for (u32 h = 0; h < QUERIES; ++h)
                sum[h][0] = vfmaq_f16(sum[h][0], a, vld1q_f16(query + h * SHORT + i)), sum[h][1] = vfmaq_f16(sum[h][1], b, vld1q_f16(query + h * SHORT + i + 8));
        }
        float all = 0;
        for (u32 h = 0; h < QUERIES; ++h) {
            const float16x8_t both = vaddq_f16(sum[h][0], sum[h][1]);
            all += std::max(0.f, vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(both)), vcvt_high_f32_f16(both))));
        }
        return all;
    }
#else
    static float found(const __fp16 *query, const __fp16 *key) {
        float all = 0;
        for (u32 h = 0; h < QUERIES; ++h) {
            float sum = 0;
            for (u32 i = 0; i < SHORT; ++i)
                sum += float(query[h * SHORT + i]) * float(key[i]);
            all += std::max(0.f, sum);
        }
        return all;
    }
#endif
};

// The places of the cache that the networks for replies see, in slots of a group each.
struct Places {
    using u32 = uint32_t;
    static constexpr u32 GROUP = Sights::GROUP;
    static constexpr __fp16 NEVER = -1000;
    std::vector<u32> sizes; // How many slots the networks see, the smaller ones first. All see the same ones from the start.
    u32 slots = 0;          // For the next run.
    std::vector<int> slot_of;   // Of each group, or -1.
    std::vector<int> holds;     // The group in each slot, or -1.
    std::vector<uint64_t> used; // When each slot was last wanted.
    uint64_t clock = 0;
    std::vector<std::pair<u32, u32>> fresh; // The groups that must be copied before the next run, as (group, slot).
    u32 dropped = 0;                        // Groups that found no room, over all passes.

    // For a text of up to `most` tokens, and networks that see so many places.
    void reset(u32 most, const std::vector<u32> &places) {
        sizes.clear();
        for (u32 n : places)
            sizes.push_back(n / GROUP);
        slot_of.assign(most / GROUP + 2, -1), holds.assign(sizes.back(), -1), used.assign(sizes.back(), 0), clock = 0, fresh.clear(), dropped = 0;
    }

    // Choose for the `n` tokens behind the first `s.count`, and write the mask: a row for each of `rows` tokens, with all places
    // and then `rows` more for the tokens of the pass, in whole eights. Returns how many places the network must see.
    u32 choose(Sights &s, const __fp16 *asked, u32 n, u32 rows, __fp16 *mask) {
        const u32 first = s.count, here = first / GROUP, held = first % GROUP; // The last group may be there in part.
        s.extend(asked, n);
        const u32 most = (first + n) / GROUP + 1;
        thread_local std::vector<uint8_t> seen;
        thread_local std::vector<float> margin, best;
        thread_local std::vector<u32> wanted;
        seen.assign(size_t(n) * most, 0), margin.assign(most, 0), best.assign(most, -INFINITY), wanted.clear();
        const u32 there = here + (held > 0); // Groups of which the cache has anything.
        for (u32 t = 0; t < n; ++t) {
            uint8_t *mine = &seen[size_t(t) * most];
            for (u32 g = s.choose(asked + size_t(t) * (Sights::QUERIES + 1) * Sights::SHORT, first + t, mine, margin.data()); g < most; ++g)
                mine[g] = 1, margin[g] = INFINITY; // Not a whole group yet.
            for (u32 g = 0; g < there; ++g)
                if (mine[g])
                    best[g] = std::max(best[g], margin[g]);
        }
        for (u32 g = 0; g < there; ++g)
            if (best[g] > -INFINITY)
                wanted.push_back(g);
        slots = sizes.back();
        for (size_t i = sizes.size(); i-- > 0 && wanted.size() <= sizes[i];)
            slots = sizes[i];
        if (wanted.size() > slots) { // Seldom. Give up those that nobody wants much.
            std::nth_element(wanted.begin(), wanted.begin() + slots, wanted.end(), [&](u32 a, u32 b) { return best[a] > best[b]; });
            for (size_t i = slots; i < wanted.size(); ++i, ++dropped)
                for (u32 t = 0; t < n; ++t)
                    seen[size_t(t) * most + wanted[i]] = 0;
            wanted.resize(slots);
        }
        ++clock, fresh.clear();
        thread_local std::vector<u32> missing;
        missing.clear();
        for (u32 g : wanted)
            if (slot_of[g] >= 0 && u32(slot_of[g]) < slots)
                used[slot_of[g]] = clock;
            else
                missing.push_back(g);
        if (!missing.empty()) {
            thread_local std::vector<u32> free;
            free.clear();
            for (u32 p = 0; p < slots; ++p)
                if (used[p] != clock)
                    free.push_back(p);
            std::partial_sort(free.begin(), free.begin() + missing.size(), free.end(), [&](u32 a, u32 b) { return used[a] < used[b]; });
            for (size_t i = 0; i < missing.size(); ++i) {
                const u32 p = free[i], g = missing[i];
                if (holds[p] >= 0)
                    slot_of[holds[p]] = -1;
                if (slot_of[g] >= 0) // It lay where the smaller network does not see it.
                    holds[slot_of[g]] = -1;
                holds[p] = g, slot_of[g] = p, used[p] = clock, fresh.push_back({g, p});
            }
        }
        const u32 places = slots * GROUP, wide = places + (rows + 7) / 8 * 8;
        for (u32 t = 0; t < rows; ++t) {
            __fp16 *line = mask + size_t(t) * wide;
            std::fill(line, line + wide, NEVER);
            line[places + t] = 0;
            if (t >= n)
                continue;
            const uint8_t *mine = &seen[size_t(t) * most];
            for (u32 g : wanted)
                if (mine[g])
                    std::memset(line + slot_of[g] * GROUP, 0, (g == here ? held : GROUP) * sizeof(__fp16));
            for (u32 u = 0; u < t; ++u)
                if (mine[(first + u) / GROUP])
                    line[places + u] = 0;
        }
        return places;
    }
};
