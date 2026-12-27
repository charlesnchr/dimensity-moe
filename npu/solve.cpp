// Check matrix.h on the phone against DeltaNet's plain formula, and time it.
// usage: solve [TOKENS]
//
// The state and the products that the NPU would return are worked out here in double precision and rounded to FP16.
#include "matrix.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <vector>

using half = __fp16;
constexpr unsigned N = WIDTH;

static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(int argc, char **argv) {
    const unsigned tokens = argc > 1 ? std::atoi(argv[1]) : AT_ONCE;
    if (!tokens || tokens > AT_ONCE)
        return std::printf("usage: solve [TOKENS], up to %u\n", AT_ONCE), 2;
    bool good = true;
    for (const bool forgetful : {false, true}) { // Some heads forget nearly everything with each token, and some never do.
        std::mt19937 random(1);
        const auto draw = [&](size_t n, float size) {
            std::uniform_real_distribution<float> d(-size, size);
            std::vector<half> v(n);
            for (half &x : v)
                x = d(random);
            return v;
        };
        const auto keys = draw(AT_ONCE * N, 0.1f), queries = draw(AT_ONCE * N, 0.1f), state = draw(N * N, 1), values = draw(AT_ONCE * N, 1);
        std::vector<float> left(AT_ONCE), beta(AT_ONCE, 0.3f);
        for (unsigned t = 0; t < AT_ONCE; ++t)
            left[t] = forgetful ? (t % 5 ? 1e-9f : 1e-20f) : t == 50 ? 0 : t % 9 == 4 ? 0.01f : 0.98f;
        // What the network returns: each key and then each query times the state, and times every key.
        std::vector<half> seen(2 * AT_ONCE * N), like(2 * AT_ONCE * AT_ONCE);
        const auto product = [&](const half *a, const half *b) {
            double sum = 0;
            for (unsigned i = 0; i < N; ++i)
                sum += double(a[i]) * b[i];
            return half(sum);
        };
        for (unsigned t = 0; t < 2 * AT_ONCE; ++t) {
            const half *x = t < AT_ONCE ? &keys[t * N] : &queries[(t - AT_ONCE) * N];
            for (unsigned j = 0; j < N; ++j)
                seen[t * N + j] = product(x, &state[j * N]), like[t * AT_ONCE + j] = product(x, &keys[j * N]);
        }
        // The plain formula, one token after another. In the end each write counts as much as is left of it.
        std::vector<double> s(state.begin(), state.end()), reads(tokens * N), writes(tokens * N);
        for (unsigned t = 0; t < tokens; ++t)
            for (unsigned j = 0; j < N; ++j) {
                double *row = &s[j * N], before = 0, after = 0;
                for (unsigned i = 0; i < N; ++i)
                    row[i] *= left[t], before += row[i] * keys[t * N + i];
                const double write = (values[t * N + j] - before) * beta[t];
                for (unsigned i = 0; i < N; ++i)
                    row[i] += write * keys[t * N + i], after += row[i] * queries[t * N + i];
                writes[t * N + j] = write, reads[t * N + j] = after;
            }
        for (unsigned t = 0; t < tokens; ++t)
            for (unsigned later = t + 1; later < tokens; ++later)
                for (unsigned j = 0; j < N; ++j)
                    writes[t * N + j] *= left[later];
        for (const bool unit : {false, true}) {
            if (unit && !has_tiles()) {
                std::printf("no matrix unit\n");
                continue;
            }
            alignas(64) static float out[AT_ONCE][N];
            static Between between;
            std::vector<half> write(AT_ONCE * N, half(9));
            const Lot lot{seen.data(), like.data(), values.data(), N, left.data(), beta.data(), tokens, out, write.data()};
            const auto run = [&] { unit ? (between.load(lot), solve_on_tiles(lot, between)) : solve(lot); };
            run();
            double off = 0, size = 0, off2 = 0, size2 = 0, beyond = 0;
            for (unsigned i = 0; i < tokens * N; ++i) {
                off += std::pow(out[0][i] - reads[i], 2), size += reads[i] * reads[i];
                off2 += std::pow(write[i] - writes[i], 2), size2 += writes[i] * writes[i];
            }
            for (unsigned i = tokens * N; i < AT_ONCE * N; ++i) // Nothing may be written for tokens that are not there.
                beyond += std::fabs(double(write[i]));
            double best = 1e9;
            for (const double end = now() + 200000; now() < end;) {
                const double start = now();
                run(), best = std::min(best, now() - start);
            }
            const double a = std::sqrt(off / size), b = std::sqrt(off2 / size2);
            good &= a < 1e-3 && b < 1e-3 && !beyond;
            std::printf("%s, %s: error of what is read %.2g, of what is written %.2g, %.0f us a head\n", forgetful ? "forgetful" : "usual", unit ? "matrix unit" : "vector unit", a, b, best);
        }
    }
    std::printf(good ? "GOOD\n" : "FAIL\n");
    return !good;
}
