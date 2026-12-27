// How the next word is drawn from the model's scores. With a heat of 0 it is always the best one. Otherwise as in vLLM: the
// scores are divided by the heat (temperature), only the `few` best stay (top-k), of those only the best that together have
// `share` of the chances (top-p), and none below `least` of the best one's (min-p). Words that the reply already has lose
// `again` first (presence penalty).
//
// A pass also checks words that the drafter guessed. The model draws its own word there all the same, and a guess counts only if
// it is that word. So the reply has exactly the model's chances. To draw the guesses too and take them by rejection sampling, as
// arxiv.org/abs/2211.17192 does, was no better here: 86.0% passed, and 86.5% of the drafter's best ones, over 593 places.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

struct Taste {
    static constexpr uint32_t MANY = 64; // Words that are looked at. The model's makers say that 20 should stay.
    float heat = 0, share = 1, least = 0, again = 0;
    uint32_t few = MANY;
    bool draws() const { return heat > 0; }

    // From "t=1 p=0.95 k=20" and so on. What is not a number, or makes no sense, changes nothing.
    void take(const std::string &one) {
        char *end = nullptr;
        const float v = one.size() > 2 && one[1] == '=' ? std::strtof(one.c_str() + 2, &end) : 0;
        if (!end || *end || end == one.c_str() + 2 || !std::isfinite(v))
            return;
        if (one[0] == 't')
            heat = v < 0.01f ? 0 : std::min(v, 5.f);
        else if (one[0] == 'p')
            share = v > 0 && v < 1 ? v : 1;
        else if (one[0] == 'm')
            least = std::clamp(v, 0.f, 1.f);
        else if (one[0] == 'a')
            again = std::clamp(v, -2.f, 2.f);
        else if (one[0] == 'k')
            few = v >= 1 && v < MANY ? uint32_t(v) : MANY;
    }
};

struct Likely {
    int id;
    float p; // A score at first, then a chance.
};
using Chances = std::vector<Likely>;

// Turn scores into chances, best first, without those that may not be drawn.
inline void to_chances(Chances &some, const Taste &taste) {
    const auto better = [](const Likely &a, const Likely &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); };
    const size_t few = std::min<size_t>(some.size(), taste.few);
    std::partial_sort(some.begin(), some.begin() + few, some.end(), better), some.resize(few);
    if (some.empty())
        return;
    const float best = some[0].p;
    float all = 0, sum = 0;
    for (Likely &w : some)
        all += w.p = std::exp((w.p - best) / taste.heat);
    size_t n = 0;
    while (n < some.size() && (!n || ((taste.share >= 1 || sum < taste.share * all) && some[n].p >= taste.least)))
        sum += some[n++].p;
    some.resize(n);
    for (Likely &w : some)
        w.p /= sum;
}

struct Dice {
    std::mt19937_64 source{std::random_device{}()};
    float roll() { return float(source() >> 40) / float(1 << 24); } // From 0, and below 1.

    // The weights need not add up to 1.
    int draw(const Chances &some) {
        float all = 0;
        for (const Likely &w : some)
            all += w.p;
        float left = roll() * all;
        for (const Likely &w : some)
            if (w.p > 0 && (left -= w.p) < 0)
                return w.id;
        return std::max_element(some.begin(), some.end(), [](const Likely &a, const Likely &b) { return a.p < b.p; })->id;
    }
};
