// sights.h on this machine, for the tests: what every token of a text would see on the phone.
#define __fp16 _Float16
#include "../sights.h"

// The text goes through passes of `width` tokens, of which `kept` stay. `out` is [token, earlier token] and gets 1 for what a token
// that stays sees, worked out from the mask and from which token each place holds by then. Returns the groups without room.
extern "C" int replies(const _Float16 *asked, int count, const _Float16 *query_gain, const _Float16 *key_gain, const int *width, const int *kept, int passes, int rows, int small, int large, uint8_t *out) {
    Sights s{query_gain, key_gain};
    Places p;
    s.reset(count), p.reset(count, {uint32_t(small), uint32_t(large)});
    std::vector<int> token(large, -1);
    const uint32_t G = Sights::GROUP, ROW = 5 * Sights::SHORT;
    std::vector<_Float16> mask(size_t(rows) * (large + 8));
    for (int k = 0; k < passes; ++k) {
        const uint32_t first = s.count;
        const uint32_t places = p.choose(s, asked + size_t(first) * ROW, width[k], rows, mask.data()), wide = places + (rows + 7) / 8 * 8;
        for (auto [group, slot] : p.fresh)
            for (uint32_t i = 0; i < G; ++i)
                token[slot * G + i] = group * G + i < first ? int(group * G + i) : -1;
        for (int t = 0; t < kept[k]; ++t)
            for (uint32_t i = 0; i < wide; ++i)
                if (mask[t * wide + i] == 0) {
                    const int who = i < places ? token[i] : int(first + i - places);
                    if (who < 0 || who > int(first) + t || out[size_t(first + t) * count + who]++)
                        return -1; // Nobody is there, or it was not there yet, or it is there twice.
                }
        s.commit(asked + size_t(first) * ROW, kept[k]);
        for (int t = 0; t < kept[k]; ++t)
            if (const int slot = p.slot_of[(first + t) / G]; slot >= 0)
                token[slot * G + (first + t) % G] = first + t;
    }
    return p.dropped;
}
// What the tokens see that are read `lot` at a time, of whole groups only.
extern "C" void lots(const _Float16 *asked, int count, const _Float16 *query_gain, const _Float16 *key_gain, int lot, uint8_t *out) {
    Sights s{query_gain, key_gain};
    s.reset(count);
    for (int a = 0; a < count; a += lot) {
        const int n = std::min(lot, count - a);
        s.extend(asked + size_t(a) * 5 * Sights::SHORT, n);
        for (int t = 0; t < n; ++t)
            s.choose(asked + size_t(a + t) * 5 * Sights::SHORT, a + t, out + size_t(a + t) * (count / 4 + 1));
        s.commit(asked + size_t(a) * 5 * Sights::SHORT, n);
    }
}
