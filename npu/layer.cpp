// Build and time parts of one real Qwen4 layer, or all of it in one submission.
// usage: layer make PART TOKENS DIR NET    compile. DIR holds the weights that layer_trial.py wrote
//        layer fixed PART TOKENS DIR NET   the same graph with constant expert weights, for rebind.py
//        layer compact PART TOKENS DIR NET constant experts from DIR, and every large matrix below 4 bits
//        layer run NET PLAN ROUNDS         run with the files listed in PLAN and time it
//        layer swap NET PLAN CHOICE ROUNDS   the same, with other experts below 4 bits in every run
//        layer commit TOKENS THREADS ROUNDS TAG   the CPU's update of 30 DeltaNet states, from a run's results
//
// PART   nothing  one small operation, for the cost of a launch
//        mix      one hyper-connection mix and combine
//        delta    DeltaNet, reading its state. The CPU updates the state.
//        project  only DeltaNet's two input projections
//        head     a projection to 32,768 outputs, for the cost of the vocabulary's 248,320
//        recur    only its convolution and state read
//        front    mix, DeltaNet, combine, mix, router scores
//        attention, full   the same two for an attention layer. CONTEXT in the environment sets the cache's length.
//                 It must be a multiple of 8, or the compiled network gives wrong results without an error.
//        steps    attention with its inner results, to find an error
//        experts:N  N experts for all tokens, the shared expert and the final combine. The CPU chooses.
//        step:N   experts:N, then the front of the next layer. A model would submit this once per layer.
//        turn:N   the same with the front of an attention layer
//        asks:N, looks   the same in two halves, between which the CPU chooses what each token looks at
//        words:N  step:N with the n-gram embedding added before the front, as layer 1 needs
//        last:N   experts:N, then the final mix and the scores of all 248,320 words, in eight slices
//        draft    the drafter, with B rows in a block and a cache of CONTEXT tokens. CONTEXT + 2 B must be a multiple of 8.
//        whole:N  N entire layers. The vector unit picks each token's experts and copies their weights.
//        wide:NAME   one of the networks that read a prompt, for many tokens at once. See `wide_part` and prompt.h.
//
// PLAN has a line for each input, `in FILE OFFSET BYTES`, then for each output, `out FILE BYTES`.
// Entries with the same FILE share one buffer. `copy` is where the vector unit puts the chosen experts.
#include "session.h"
#include <arm_neon.h>
#include <atomic>
#include <bit>
#include <cmath>
#include <thread>

constexpr u32 H = 2048, INNER = 512, KEYS = 16, VALUES = 32, DIM = 128, CHOSEN = 6, BANK = 48;
constexpr float UNIT = 1.0f / 64, ALMOST_NOTHING = 1e-7f;

struct Layer : Graph {
    std::string dir;
    u32 B;
    bool fixed, compact = false;
    Layer(std::string d, u32 tokens, bool constant) : dir(std::move(d)), B(tokens), fixed(constant) {}

    // Layers of a chain share their constants, or a deep one would not fit in memory while it compiles.
    std::map<std::string, u32> known;
    u32 file(const std::string &name, Shape dims) {
        const auto [at, fresh] = known.try_emplace(name);
        if (fresh)
            at->second = constant(F16, dims, load<half>(dir + "/" + name + ".f16", product(dims)));
        return at->second;
    }
    u32 input(int type, Shape dims, float scale = 0) {
        inputs.push_back(tensor(type, dims, scale));
        return inputs.back();
    }
    // INT4 weights with one scale for each row. The compiler refuses such a scale in the weights' type when the
    // input is floating point, but it folds this MUL into the matrix command, so it costs nothing.
    // One core unpacks a million weights in 14 us, so a matrix of more than SPLIT million goes to several cores, in parts.
    const float split = std::getenv("SPLIT") ? std::atof(std::getenv("SPLIT")) : 0;
    u32 packed(u32 x, const std::string &name, u32 rows) {
        const u32 cols = shapes[x][1];
        if (const float size = float(rows) * cols / (1 << 20); split && size > split) {
            const u32 parts = std::min<u32>(4, std::bit_ceil(u32(std::ceil(size / split)))), each = rows / parts;
            Shape some;
            for (u32 k = 0; k < parts; ++k)
                some.push_back(packed_part(x, name, rows, cols, {{k * each, each}}, 0));
            return join(some, 1);
        }
        const auto [at, fresh] = known.try_emplace(name + ".q4");
        if (fresh)
            // Below 4 bits these are INT8, with an escape code for the few large weights that INT4 would clip.
            at->second = constant(compact ? I8 : I4, {rows, cols}, load<int8_t>(dir + "/" + name + ".q4", size_t(rows) * cols), UNIT);
        // A bias costs nothing. It takes out the part of the rounding error that is the same for every token.
        u32 bias = 0;
        const bool shifted = !access((dir + "/" + name + ".bias.f16").c_str(), R_OK);
        if (shifted)
            bias = file(name + ".bias", {rows});
        return mul(dense(x, at->second, rows, shifted ? &bias : nullptr), file(name + ".scale", {1, rows}));
    }
    // a * x + b for each of n values, as one operation.
    u32 affine(u32 x, const std::vector<half> &a, float b) {
        const u32 n = a.size(), y = real(shapes[x]);
        std::vector<half> m(n * n);
        for (u32 i = 0; i < n; ++i)
            m[i * n + i] = a[i];
        op(NEURON_FULLY_CONNECTED, {x, constant(F16, {n, n}, m), constant(F16, {n}, std::vector<half>(n, half(b))), integer(0)}, {y});
        return y;
    }
    u32 total(u32 a, int axis) {
        Shape dims = shapes[a];
        dims[axis] = 1;
        const u32 y = real(dims);
        op(NEURON_REDUCE_SUM, {a, integers({axis}), flag(true)}, {y});
        return y;
    }
    u32 unit(u32 a) {
        const u32 y = real(shapes[a]);
        op(NEURON_L2_NORMALIZATION, {a, integer(int(shapes[a].size()) - 1)}, {y});
        return y;
    }
    // Each row over the root of its sum of squares plus `floor`, which the operation above lacks. A further channel holds
    // the root of the floor. The operation is safe from overflow, where a sum of squares beyond 65,504 is not.
    u32 unit(u32 a, float floor) {
        const u32 n = shapes[a][0], wide = shapes[a][1];
        std::vector<half> more(n * 16);
        for (u32 i = 0; i < n; ++i)
            more[16 * i] = std::sqrt(floor);
        return cut(unit(join({a, constant(F16, {n, 16}, more)}, 1)), 1, 0, wide);
    }
    static constexpr float FLOOR = 1e-6f * H;
    // The four streams of the residual at unit length. Early layers get small ones, and have a file `faint`.
    u32 streams(u32 residual) {
        const u32 r = reshape(residual, {4 * B, H});
        const bool faint = !std::getenv("PLAIN") && !access((dir + "/faint").c_str(), R_OK);
        return reshape(faint ? unit(r, FLOOR) : unit(r), {B, 4 * H});
    }

    // Some rows and columns of a large matrix as a matrix of its own, so that several cores can share the work. `rows` are
    // pairs of a first row and a count. The bias goes with the first columns.
    using Ranges = std::vector<std::pair<u32, u32>>;
    template <class T> std::vector<T> picked_from(const std::vector<T> &all, const Ranges &ranges) {
        std::vector<T> some;
        for (const auto &[first, count] : ranges)
            some.insert(some.end(), all.begin() + first, all.begin() + first + count);
        return some;
    }
    std::vector<half> values(const std::string &name, u32 count) { return load<half>(dir + "/" + name + ".f16", count); }
    u32 packed_part(u32 x, const std::string &name, u32 rows, u32 cols, const Ranges &ranges, u32 col) {
        const u32 some = shapes[x][1];
        const auto q = load<int8_t>(dir + "/" + name + ".q4", size_t(rows) * cols);
        std::vector<int8_t> mine;
        for (const auto &[first, count] : ranges)
            for (u32 r = first; r < first + count; ++r)
                mine.insert(mine.end(), &q[size_t(r) * cols + col], &q[size_t(r) * cols + col] + some);
        const u32 n = mine.size() / some;
        u32 bias = 0;
        const bool shifted = !col && !access((dir + "/" + name + ".bias.f16").c_str(), R_OK);
        if (shifted)
            bias = constant(F16, {n}, picked_from(values(name + ".bias", rows), ranges));
        return mul(dense(x, constant(I8, {n, some}, mine, UNIT), n, shifted ? &bias : nullptr), constant(F16, {1, n}, picked_from(values(name + ".scale", rows), ranges)));
    }
    u32 sum(Shape a) {
        for (; a.size() > 1; a.resize((a.size() + 1) / 2)) {
            for (u32 k = 0; k + 1 < a.size(); k += 2)
                a[k / 2] = add(a[k], a[k + 1]);
            if (a.size() % 2)
                a[a.size() / 2] = a.back();
        }
        return a[0];
    }
    // The four streams of the residual go side by side, a core for each.
    static constexpr u32 STREAMS = 4;
    const int way = std::getenv("WAY") ? std::atoi(std::getenv("WAY")) : 0;
    std::pair<u32, u32> mix(const Shape &residual, const std::string &block) {
        const bool faint = !std::getenv("PLAIN") && !access((dir + "/faint").c_str(), R_OK);
        const auto gain = load<half>(dir + "/" + block + ".gain.f16", STREAMS * H);
        Shape x, low, out;
        for (u32 s = 0; s < STREAMS; ++s) {
            const u32 r = residual[s];
            x.push_back(mul(faint ? unit(r, FLOOR) : unit(r), constant(F16, {1, H}, std::vector<half>(&gain[s * H], &gain[s * H] + H))));
        }
        const u32 all = join(x, 1);
        if (way & 32) { // The matrices in one piece.
            const u32 up = packed(silu(packed(all, block + ".down", 256)), block + ".up", STREAMS * H);
            const u32 gate = way & 64 ? sigmoid(up) : 0;
            for (u32 s = 0; s < STREAMS; ++s)
                out.push_back(mul(x[s], gate ? cut(gate, 1, s * H, H) : sigmoid(cut(up, 1, s * H, H))));
        } else {
            for (u32 s = 0; s < STREAMS; ++s)
                low.push_back(packed_part(x[s], block + ".down", 256, STREAMS * H, {{0, 256}}, s * H));
            const u32 inner = silu(sum(low));
            for (u32 s = 0; s < STREAMS; ++s)
                out.push_back(mul(x[s], sigmoid(packed_part(inner, block + ".up", STREAMS * H, 256, {{s * H, H}}, 0))));
        }
        const u32 share = sigmoid(dense(all, file(block + ".inject", {STREAMS, STREAMS * H}), STREAMS));
        return {sum(out), share};
    }
    Shape combine(const Shape &residual, u32 block, u32 share) {
        Shape out;
        for (u32 s = 0; s < STREAMS; ++s)
            out.push_back(add(residual[s], both(NEURON_MUL, block, cut(share, 1, s, 1), {B, H})));
        return out;
    }
    // Returns the mixed stream and half of each residual stream's share of the block's result. Constant factors
    // are folded into the weights: every operation costs the hardware several microseconds, however small.
    std::pair<u32, u32> mix(u32 residual, const std::string &block) {
        const u32 x = mul(streams(residual), file(block + ".gain", {1, 4 * H}));
        const u32 share = sigmoid(dense(x, file(block + ".inject", {4, 4 * H}), 4));
        const u32 low = silu(packed(x, block + ".down", 256));
        const u32 gated = reshape(mul(x, sigmoid(packed(low, block + ".up", 4 * H))), {B, 4, H});
        return {reshape(total(gated, 1), {B, H}), share};
    }
    u32 combine(u32 residual, u32 block, u32 share) {
        // A product, because the matrix unit does not broadcast both sides of a MUL.
        const u32 part = matmul(reshape(share, {B, 4, 1}), reshape(block, {B, 1, H}), false, false);
        return add(residual, reshape(part, {B, 4 * H}));
    }

    // The CPU updates the state afterwards from `keys`, `rate` and the updates, for the tokens that were accepted. The
    // update of token t is `update` minus the sum over earlier tokens s of back[t, s] times theirs.
    struct Delta {
        u32 out, history, update, keys, rate, back;
        Shape rest() const { return back ? Shape{history, update, keys, rate, back} : Shape{history, update, keys, rate}; }
    };
    // Sums of channels: result i is the sum of factor * x[channel] over the terms of row i.
    using Terms = std::vector<std::pair<u32, float>>;
    u32 gather(u32 x, const std::vector<Terms> &rows) {
        const u32 n = rows.size(), wide = shapes[x][1];
        std::vector<half> m(n * wide);
        for (u32 i = 0; i < n; ++i)
            for (const auto &[channel, factor] : rows[i])
                m[i * wide + channel] += factor;
        return dense(x, constant(F16, {n, wide}, m), n);
    }
    // W (1 + L)^-1 for each head, where `both` holds the entries of W and then of L, two matrices of B x B. W is lower
    // triangular and L strictly so. As L^8 = 0 for up to eight tokens, this is W (1 - L) (1 + L^2) (1 + L^4). Products of
    // small matrices are slow on the hardware, one for each head, but products of channels are not.
    u32 resolved(u32 both) {
        const u32 square = B * B;
        std::vector<Terms> x(square), power(square); // The product so far and the next power of L, in channels of `all`.
        for (u32 t = 0; t < B; ++t)
            for (u32 s = 0; s <= t; ++s) {
                x[t * B + s] = {{t * B + s, 1}};
                if (s < t)
                    power[t * B + s] = {{square + t * B + s, 1}};
            }
        u32 all = both, wide = 2 * square;
        for (u32 reach = 1; reach < B; reach *= 2) { // power[t, s] is zero if t - s < reach.
            std::vector<Terms> left, right, y = x, next(square);
            const auto product = [&](const Terms &a, const Terms &b) {
                left.push_back(a), right.push_back(b);
                return u32(wide + left.size() - 1);
            };
            for (u32 t = 0; t < B; ++t)
                for (u32 s = 0; s <= t; ++s) {
                    for (u32 r = s + reach; r <= t; ++r)
                        y[t * B + s].push_back({product(x[t * B + r], power[r * B + s]), reach == 1 ? -1 : 1});
                    for (u32 r = s + reach; r + reach <= t && 2 * reach < B; ++r)
                        next[t * B + s].push_back({product(power[t * B + r], power[r * B + s]), 1});
                }
            all = join({all, mul(gather(all, left), gather(all, right))}, 1);
            wide += left.size(), x = y, power = next;
        }
        return gather(all, x);
    }
    // Half of rate * log(1 + e^z), from z / 2. There is no LOG, so use log(1 + e^z) = max(z, 0) + log(1 + u) with
    // u = e^-|z|, and log(1 + u) = 2 atanh(w) with w = u / (2 + u), which is the sigmoid of -|z| - log 2. As w is at most
    // 1/3, three terms of the series are right to 0.02%. Without the absolute value they fail above z = 0.
    u32 decay(u32 z) { return decay(z, file("delta.rate", {1, VALUES})); }
    u32 decay(u32 z, u32 rate) {
        const auto same = [&](float v) { return std::vector<half>(shapes[z][1], half(v)); };
        const u32 w = sigmoid(affine(each(NEURON_ABS, z), same(-2), -std::log(2.f)));
        const u32 w2 = mul(w, w), s = mul(w2, affine(w2, same(1 / 5.f), 1 / 3.f));
        return mul(add(mul(w, affine(s, same(1), 1)), each(NEURON_RELU, z)), rate);
    }
    u32 less(u32 a, u32 b) { return both(NEURON_SUB, a, b, shapes[a]); }
    u32 project(u32 x, u32 &z) {
        z = packed(x, "delta.z", VALUES * DIM);
        return packed(x, "delta.qkv", 4 * KEYS * DIM);
    }
    Delta delta(u32 x) {
        const u32 state = input(F16, {VALUES, DIM, DIM}), before = input(F16, {3, 8192});
        u32 z = 0;
        const u32 flat = project(x, z);
        Delta d = recur(x, flat, state, before);
        d.out = packed(mul(d.out, sigmoid(z)), "delta.out", H);
        return d;
    }
    // Convolution and state read. `out` still needs its gate and projection.
    Delta recur(u32 x, u32 flat, u32 state, u32 before) {
        const u32 beta = dense(x, file("delta.b", {VALUES, H}), VALUES), z = real({B, VALUES});
        op(NEURON_FULLY_CONNECTED, {x, file("delta.a", {VALUES, H}), file("delta.offset", {VALUES}), integer(0)}, {z});
        return recur(flat, state, before, file("delta.kernel", {1, 4, 1, 8192}), beta, decay(z));
    }
    // DeltaNet in lanes. Each has a quarter of the heads and goes its own way from its rows of the projections to its columns
    // of the last matrix. In memory a lane's queries, keys and values lie together.
    static constexpr u32 LANES = 4;
    u32 delta(u32 x, Shape &kept) {
        Shape states, befores, gates, out;
        std::vector<Delta> d;
        const u32 keys = KEYS / LANES * DIM, heads = VALUES / LANES;
        for (u32 g = 0; g < LANES; ++g)
            states.push_back(input(F16, {heads, DIM, DIM})), befores.push_back(input(F16, {3, 8192 / LANES}));
        const auto kernel = values("delta.kernel", 4 * 8192);
        for (u32 g = 0; g < LANES; ++g) {
            const Ranges mine{{g * keys, keys}, {(LANES + g) * keys, keys}, {(2 * LANES + 2 * g) * keys, 2 * keys}}, head{{g * heads, heads}};
            const u32 flat = packed_part(x, "delta.qkv", 8192, H, mine, 0);
            std::vector<half> taps;
            for (u32 k = 0; k < 4; ++k) {
                const auto some = picked_from(std::vector<half>(&kernel[k * 8192], &kernel[k * 8192] + 8192), mine);
                taps.insert(taps.end(), some.begin(), some.end());
            }
            const auto rows = [&](const char *name) {
                const auto all = values(name, VALUES * H);
                return constant(F16, {heads, H}, std::vector<half>(&all[g * heads * H], &all[g * heads * H] + heads * H));
            };
            const u32 beta = dense(x, rows("delta.b"), heads), offset = constant(F16, {heads}, picked_from(values("delta.offset", VALUES), head));
            const u32 rate = decay(dense(x, rows("delta.a"), heads, &offset), constant(F16, {1, heads}, picked_from(values("delta.rate", VALUES), head)));
            d.push_back(recur(flat, states[g], befores[g], constant(F16, {1, 4, 1, 8192 / LANES}, taps), beta, rate));
        }
        for (u32 g = 0; g < LANES; ++g) {
            const u32 z = packed_part(x, "delta.z", VALUES * DIM, H, {{g * heads * DIM, heads * DIM}}, 0);
            out.push_back(packed_part(mul(d[g].out, sigmoid(z)), "delta.out", H, VALUES * DIM, {{0, H}}, g * heads * DIM));
            const Shape rest = d[g].rest();
            kept.insert(kept.end(), rest.begin(), rest.end());
        }
        return sum(out);
    }
    //
    // The state S is read once for all tokens. Token t should see S after the updates u of the tokens before it:
    //   S_t = c_t S + sum over s <= t of g_st u_s k_s', with u_t = beta_t (v_t - S_{t-1} k_t after its decay)
    // Here c_t is what is left of S after t decays, and g_st what is left of u_s. Rows are q_1..q_B, k_1..k_B.
    Delta recur(u32 flat, u32 state, u32 before, u32 kernel, u32 beta_input, u32 decays) {
        const u32 VALUES = shapes[state][0], KEYS = VALUES / 2, FLAT = shapes[flat][1]; // These heads only.
        const u32 lined = join({before, flat}, 0), raw = real({1, B, 1, FLAT});
        op(NEURON_DEPTHWISE_CONV_2D,
           {reshape(lined, {1, B + 3, 1, FLAT}), kernel, fill({FLAT}, 0), integer(0), integer(0),
            integer(0), integer(0), integer(1), integer(1), integer(1), integer(0)},
           {raw});
        const u32 mixed = silu(reshape(raw, {B, FLAT}));
        const u32 pairs = reshape(unit(reshape(cut(mixed, 1, 0, 2 * KEYS * DIM), {2 * B * KEYS, DIM})), {B, 2, KEYS, DIM});
        const u32 once = reshape(turn(pairs, {2, 1, 0, 3}), {KEYS, 1, 2 * B * DIM});
        const u32 rows = reshape(join({once, once}, 1), {VALUES, 2 * B, DIM}); // Two value heads share a key head.
        const auto by_head = [&](u32 a, Shape dims) { return reshape(B > 1 ? turn(a, {1, 0}) : a, dims); };
        const u32 all = reshape(cut(mixed, 1, 2 * KEYS * DIM, VALUES * DIM), {B, VALUES, DIM});
        const u32 values = B > 1 ? turn(all, {1, 0, 2}) : reshape(all, {VALUES, 1, DIM});
        const u32 beta = by_head(sigmoid(beta_input), {VALUES, B, 1}), rate = by_head(decays, {VALUES, B});
        // Decays add up in the exponent, so constant matrices give every sum that is needed.
        std::vector<half> since(2 * B * B), between(2 * B * B * B), none(2 * B * B);
        for (u32 row = 0; row < 2 * B; ++row)
            for (u32 s = 0, t = row % B; s < B; ++s) {
                since[row * B + s] = s <= t;
                const bool counts = row < B ? s <= t : s < t;
                none[row * B + s] = counts ? 0 : -60; // e^-60 is zero.
                for (u32 i = s + 1; i <= t && counts; ++i)
                    between[(row * B + s) * B + i] = -2;
            }
        const u32 half_sum = dense(rate, constant(F16, {2 * B, B}, since), 2 * B), tanh = each(NEURON_TANH, half_sum);
        const u32 lost = real({VALUES, 2 * B}); // 1 - c, accurate when it is tiny.
        op(NEURON_DIV, {tanh, affine(tanh, std::vector<half>(2 * B, half(0.5f)), 0.5f), integer(0)}, {lost});
        const u32 exponent = real({VALUES, 2 * B * B});
        op(NEURON_FULLY_CONNECTED, {rate, constant(F16, {2 * B * B, B}, between), constant(F16, {2 * B * B}, none), integer(0)}, {exponent});
        const u32 left = reshape(each(NEURON_EXP, exponent), {VALUES, 2 * B, B});

        const u32 read = matmul(rows, state, false, true);
        const u32 base = less(read, both(NEURON_MUL, read, reshape(lost, {VALUES, 2 * B, 1}), shapes[read]));
        const u32 keys = cut(rows, 1, B, B);
        const u32 weight = mul(matmul(rows, keys, false, true), left);
        const u32 first = both(NEURON_MUL, less(values, cut(base, 1, B, B)), beta, {VALUES, B, DIM});
        if (B > 8)
            std::printf("FAIL `resolved` is right for up to eight tokens\n"), _exit(2);
        const u32 square = B * B;
        u32 back = 0, share = cut(weight, 1, 0, B);
        if (B > 1) { // One token has no earlier ones to be corrected for.
            back = both(NEURON_MUL, cut(weight, 1, B, B), beta, {VALUES, B, B});
            share = resolved(join({reshape(share, {VALUES, square}), reshape(back, {VALUES, square})}, 1));
        }
        const u32 seen = add(cut(base, 1, 0, B), matmul(reshape(share, {VALUES, B, B}), first, false, false));
        // The original divides by sqrt(128) first. The constants here and in delta.out account for it.
        const u32 normal = unit(reshape(B > 1 ? turn(seen, {1, 0, 2}) : seen, {B * VALUES, DIM}), 1e-6f * DIM * DIM);
        // The next pass needs the convolution's last three inputs, but only the CPU knows how many tokens count.
        return {reshape(normal, {B, VALUES * DIM}), reshape(flat, {B, FLAT}), first, keys, rate, back};
    }

    // Full attention: 16 query heads over 2 key heads of 256 channels. Each key head has its own `keys` and `values`, which
    // hold up to CONTEXT earlier tokens and stay where they are. The CPU appends the new ones that the network returns, once
    // they are accepted. They are never joined with the new ones, because that would copy the cache. Only the scores are
    // joined. The CPU also keeps `empty`, which is 0 for a place that holds a token and very negative otherwise, and gives
    // the rotation of each new token as `cosine` and `sine`. All three are the same for every attention layer.
    struct Attention {
        u32 out;
        Shape keys, values;
    };
    static constexpr u32 HEADS = 16, PAIR = 2, EACH = HEADS / PAIR, WIDE = 256, LINES = PAIR * (EACH + 1);
    u32 context = 2048;
    std::vector<u32> steps; // Scores, their softmax and what the heads read, for each key head. `steps` returns them.
    // Queries and keys, one line of 256 for each, turned by the place of their token. Channel i turns towards i + 32, for the
    // first 64 channels of a line.
    u32 turned(u32 normal, u32 cosine, u32 sine) {
        std::vector<half> partner(WIDE * WIDE);
        for (u32 i = 0; i < 32; ++i)
            partner[i * WIDE + i + 32] = -1, partner[(i + 32) * WIDE + i] = 1;
        const u32 crossed = dense(reshape(normal, {B * LINES, WIDE}), constant(F16, {WIDE, WIDE}, partner), WIDE);
        const Shape by_line{B, LINES, WIDE};
        return add(mul(reshape(normal, by_line), cosine), mul(reshape(crossed, by_line), sine));
    }
    // What each token reads of the cache and of the new tokens up to itself, and the new keys and values.
    Attention heads(u32 flat, u32 lines, const Shape &keys, const Shape &values, u32 empty) {
        std::vector<half> later(EACH * B * B);
        for (u32 r = 0; r < EACH * B; ++r)
            for (u32 t = r / EACH + 1; t < B; ++t)
                later[r * B + t] = -1000;
        const u32 hidden = constant(F16, {1, EACH * B, B}, later);
        Attention a{};
        Shape read;
        for (u32 h = 0; h < PAIR; ++h) {
            const u32 query = reshape(cut(lines, 1, h * (EACH + 1), EACH), {1, EACH * B, WIDE}), key = reshape(cut(lines, 1, h * (EACH + 1) + EACH, 1), {1, B, WIDE});
            const u32 value = reshape(cut(flat, 1, (LINES + h) * WIDE, WIDE), {1, B, WIDE});
            Shape parts{add(matmul(query, keys[h], false, true), empty), add(matmul(query, key, false, true), hidden)};
            if (B % 8) // Rows of scores must be in whole groups of eight, or the results are wrong without an error.
                parts.push_back(fill({1, EACH * B, 8 - B % 8}, -1000));
            const u32 score = join(parts, 2), share = real(shapes[score]);
            op(NEURON_SOFTMAX, {score, constant<half>(NEURON_FLOAT16, {}, {1})}, {share});
            const u32 seen = add(matmul(cut(share, 2, 0, context), values[h], false, false), matmul(cut(share, 2, context, B), value, false, false));
            steps.insert(steps.end(), {score, share, seen});
            read.push_back(reshape(seen, {B, EACH * WIDE})), a.keys.push_back(key), a.values.push_back(value);
        }
        a.out = mul(join(read, 1), sigmoid(cut(flat, 1, (LINES + PAIR) * WIDE, HEADS * WIDE)));
        return a;
    }
    // For texts beyond what Qwen4 looks at as a whole, each token has a line of `mask` for the places of the cache and for the
    // new tokens, 0 for those that it may see. The rows of scores are then in the order of the heads, so that one mask serves
    // the EACH heads of a group.
    u32 masked(u32 score, u32 mask, u32 rows) {
        const u32 wide = shapes[score][2], share = real({EACH, rows, wide});
        op(NEURON_SOFTMAX, {add(reshape(score, {EACH, rows, wide}), mask), constant<half>(NEURON_FLOAT16, {}, {1})}, {share});
        return reshape(share, {1, EACH * rows, wide});
    }
    u32 by_head(u32 lines, u32 h) { return reshape(turn(cut(lines, 1, h * (EACH + 1), EACH), {1, 0, 2}), {1, EACH * B, WIDE}); }
    u32 by_token(u32 read) { return reshape(turn(reshape(read, {EACH, B, WIDE}), {1, 0, 2}), {B, EACH * WIDE}); }
    static u32 whole_groups(u32 n) { return (n + 7) / 8 * 8; }
    Attention chosen_heads(u32 flat, u32 lines, const Shape &keys, const Shape &values, u32 mask) {
        Attention a{};
        Shape read;
        for (u32 h = 0; h < PAIR; ++h) {
            const u32 query = by_head(lines, h), key = reshape(cut(lines, 1, h * (EACH + 1) + EACH, 1), {1, B, WIDE});
            const u32 value = reshape(cut(flat, 1, (LINES + h) * WIDE, WIDE), {1, B, WIDE});
            Shape parts{matmul(query, keys[h], false, true), matmul(query, key, false, true)};
            if (B % 8)
                parts.push_back(fill({1, EACH * B, 8 - B % 8}, 0)); // The mask hides these.
            const u32 share = masked(join(parts, 2), mask, B);
            read.push_back(by_token(add(matmul(cut(share, 2, 0, context), values[h], false, false), matmul(cut(share, 2, context, B), value, false, false))));
            a.keys.push_back(key), a.values.push_back(value);
        }
        a.out = mul(join(read, 1), sigmoid(cut(flat, 1, (LINES + PAIR) * WIDE, HEADS * WIDE)));
        return a;
    }
    bool choosy = false; // Whether each token has a mask of its own.
    Attention attention(u32 x) {
        const u32 cosine = input(F16, {B, 1, WIDE}), sine = input(F16, {B, 1, WIDE});
        const u32 empty = choosy ? input(F16, {1, B, context + whole_groups(B)}) : input(F16, {1, 1, context});
        Shape keys, values;
        for (Shape *some : {&keys, &values})
            for (u32 h = 0; h < PAIR; ++h)
                some->push_back(input(F16, {1, context, WIDE}));
        // The matrix gives, for each key head, its 8 queries and its key. Then come both values and all gates.
        const u32 flat = packed(x, "attention.in", (LINES + PAIR + HEADS) * WIDE);
        const u32 normal = mul(reshape(unit(reshape(cut(flat, 1, 0, LINES * WIDE), {B * LINES, WIDE})), {B, LINES * WIDE}), file("attention.gain", {1, LINES * WIDE}));
        Attention a = choosy ? chosen_heads(flat, turned(normal, cosine, sine), keys, values, empty) : heads(flat, turned(normal, cosine, sine), keys, values, empty);
        a.out = packed(a.out, "attention.out", H);
        return a;
    }
    u32 matmul(u32 a, u32 b, bool ta, bool tb) {
        if (const int parts = std::getenv("PARTS") ? std::atoi(std::getenv("PARTS")) : 1; parts > 1 && shapes[a][0] == VALUES) {
            Shape out;
            const u32 each = VALUES / parts;
            for (int k = 0; k < parts; ++k)
                out.push_back(product_of(cut(a, 0, k * each, each), cut(b, 0, k * each, each), ta, tb));
            return join(out, 0);
        }
        return product_of(a, b, ta, tb);
    }
    u32 product_of(u32 a, u32 b, bool ta, bool tb) {
        const Shape &p = shapes[a], &q = shapes[b];
        const u32 y = real({p[0], p[ta ? 2 : 1], q[tb ? 1 : 2]});
        op(NEURON_BATCH_MATMUL, {a, b, flag(ta), flag(tb)}, {y});
        return y;
    }

    u32 shared(u32 x) {
        const u32 gate = packed(x, "shared.gate", INNER), up = packed(x, "shared.up", INNER);
        const u32 open = sigmoid(dense(x, file("shared.open", {1, H}), 1));
        // Not before the matrix, because `open` also applies to its bias.
        return both(NEURON_MUL, packed(mul(silu(gate), up), "shared.down", H), open, {B, H});
    }
    u32 weights(u32 j, u32 seed) {
        const Shape dims = j == 2 ? Shape{H, INNER} : Shape{INNER, H};
        // With HOLLOW all slots share two matrices of zeros. The program only needs loads to redirect.
        if (compact && std::getenv("HOLLOW")) {
            const auto [at, fresh] = known.try_emplace(j == 2 ? "hollow.down" : "hollow.in");
            if (fresh)
                at->second = constant(I4, dims, load<int8_t>(dir + "/slot." + std::to_string(j == 2 ? 2 : 0) + ".q4", product(dims)), UNIT);
            return at->second;
        }
        if (compact)
            return constant(I4, dims, load<int8_t>(dir + "/slot." + std::to_string(seed) + ".q4", product(dims)), UNIT);
        if (!fixed)
            return input(I4, dims, UNIT);
        std::vector<int8_t> v(product(dims));
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = int8_t((i * 2654435761u + seed * 40503u) >> 13 & 0xFFFF) % 8;
        return constant(I4, dims, v, UNIT);
    }
    // One expert whose weights arrive at run time. `share` has a value per token.
    u32 expert(u32 x, const u32 *w, const u32 *scale, u32 share) {
        const u32 n = shapes[x][0];
        const u32 gate = mul(dense(x, w[0], INNER), scale[0]), up = mul(dense(x, w[1], INNER), scale[1]);
        return mul(dense(both(NEURON_MUL, mul(silu(gate), up), share, {n, INNER}), w[2], H), scale[2]);
    }
    // The CPU has chosen N experts. Each serves every token, and a share of zero drops those that did not want it.
    u32 chosen(u32 x, u32 n) {
        const char *how = std::getenv("EXPERTS");
        if (how && *how == 'm')
            return merged(x, n);
        if (how && *how != 'c')
            return add(shared(x), wide(x, n, *how));
        u32 sum = shared(x);
        std::vector<u32> shares, scales, w;
        for (u32 k = 0; k < n; ++k)
            shares.push_back(input(F16, {B, 1}));
        for (u32 k = 0; k < n; ++k)
            for (u32 j = 0; j < 3; ++j)
                scales.push_back(input(F16, {1, j == 2 ? H : INNER}));
        for (u32 k = 0; k < n; ++k)
            for (u32 j = 0; j < 3; ++j)
                w.push_back(weights(j, 3 * k + j));
        for (u32 k = 0; k < n; ++k)
            sum = add(sum, expert(x, &w[3 * k], &scales[3 * k], shares[k]));
        return sum;
    }
    // Both matrices to the inner channels as one, gate first.
    u32 merged(u32 x, u32 n) {
        Shape shares, scales, w, out{shared(x)};
        for (u32 k = 0; k < n; ++k)
            shares.push_back(input(F16, {B, 1}));
        for (u32 k = 0; k < n; ++k)
            for (u32 j = 0; j < 2; ++j)
                scales.push_back(input(F16, {1, j ? H : 2 * INNER}));
        for (u32 k = 0; k < n; ++k) {
            auto both = load<int8_t>(dir + "/slot." + std::to_string(3 * k) + ".q4", INNER * H);
            const auto up = load<int8_t>(dir + "/slot." + std::to_string(3 * k + 1) + ".q4", INNER * H);
            both.insert(both.end(), up.begin(), up.end());
            w.push_back(constant(I4, {2 * INNER, H}, both, UNIT)), w.push_back(weights(2, 3 * k + 2));
        }
        for (u32 k = 0; k < n; ++k) {
            const u32 inner = mul(dense(x, w[2 * k], 2 * INNER), scales[2 * k]);
            const u32 product = mul(silu(cut(inner, 1, 0, INNER)), cut(inner, 1, INNER, INNER));
            out.push_back(mul(dense(both(NEURON_MUL, product, shares[k], {B, INNER}), w[2 * k + 1], H), scales[2 * k + 1]));
        }
        u32 all = out[0];
        for (u32 k = 1; k <= n; ++k)
            all = add(all, out[k]);
        return all;
    }
    // The same with everything but the matrices done for all experts at once, because an operation costs about the same
    // for 512 channels as for 8,192. The CPU gives each token's share times the scales of `up`.
    u32 wide(u32 x, u32 n, char how) {
        const u32 first = input(F16, {1, n * INNER}), second = input(F16, {B, n * INNER}), last = input(F16, {1, n * H});
        std::vector<u32> gates, ups, w, outs;
        for (u32 k = 0; k < n; ++k)
            for (u32 j = 0; j < 3; ++j)
                w.push_back(weights(j, 3 * k + j));
        for (u32 k = 0; k < n; ++k)
            gates.push_back(dense(x, w[3 * k], INNER));
        for (u32 k = 0; k < n; ++k)
            ups.push_back(dense(x, w[3 * k + 1], INNER));
        const u32 inner = mul(mul(silu(mul(join(gates, 1), first)), join(ups, 1)), second);
        for (u32 k = 0; k < n; ++k)
            outs.push_back(dense(cut(inner, 1, k * INNER, INNER), w[3 * k + 2], H));
        if (how == 't') { // Scale and add in pairs.
            for (u32 k = 0; k < n; ++k)
                outs[k] = mul(outs[k], cut(last, 1, k * H, H));
            for (; outs.size() > 1; outs.resize((outs.size() + 1) / 2))
                for (u32 k = 0; k + 1 < outs.size(); k += 2)
                    outs[k / 2] = add(outs[k], outs[k + 1]);
            return outs[0];
        }
        if (how == 's') { // The scales are in the weights' columns, so that nothing is left but a sum.
            for (; outs.size() > 1; outs.resize((outs.size() + 1) / 2)) {
                for (u32 k = 0; k + 1 < outs.size(); k += 2)
                    outs[k / 2] = add(outs[k], outs[k + 1]);
                if (outs.size() % 2)
                    outs[outs.size() / 2] = outs.back();
            }
            return outs[0];
        }
        return reshape(total(reshape(mul(join(outs, 1), last), {B, n, H}), 1), {B, H});
    }
    // The vector unit picks six loaded experts for each token and copies them. All layers copy to the same place.
    u32 bank = 0, table = 0;
    Shape places;
    u32 picked(u32 x, u32 score) {
        u32 sum = shared(x);
        if (places.empty()) {
            bank = input(I8, {BANK, 1536, 1024}, ALMOST_NOTHING), table = input(F16, {BANK, 3072});
            for (u32 i = 0; i < 3 * CHOSEN * B; ++i)
                places.push_back(weights(i % 3, i));
        }
        const u32 best = real({B, CHOSEN}), pick = tensor(I32, {B, CHOSEN});
        op(NEURON_TOPK_V2, {cut(score, 1, 0, BANK), integer(CHOSEN)}, {best, pick});
        std::vector<half> eye(CHOSEN * CHOSEN);
        for (u32 k = 0; k < CHOSEN; ++k)
            eye[k * CHOSEN + k] = 1;
        const u32 shares = real({B, CHOSEN});
        op(NEURON_SOFTMAX, {dense(best, constant(F16, {CHOSEN, CHOSEN}, eye), CHOSEN), constant<half>(NEURON_FLOAT16, {}, {1})}, {shares});
        const u32 copy = tensor(I8, {B, CHOSEN, 1536, 1024}, ALMOST_NOTHING), scale = real({B, CHOSEN, 3072});
        op(NEURON_GATHER, {bank, integer(0), pick}, {copy});
        op(NEURON_GATHER, {table, integer(0), pick}, {scale});
        const u32 piece = tensor(I8, {1, 1, 2, 1024}, ALMOST_NOTHING), flat = tensor(I8, {1, H}, ALMOST_NOTHING), wait = real({1, H});
        op(NEURON_STRIDED_SLICE,
           {copy, integers({int(B) - 1, int(CHOSEN) - 1, 1534, 0}), integers({int(B), int(CHOSEN), 1536, 1024}),
            integers({1, 1, 1, 1}), integer(0), integer(0), integer(0)},
           {piece});
        op(NEURON_RESHAPE, {piece, integers({1, int(H)})}, {flat});
        op(NEURON_DEQUANTIZE, {flat}, {wait});
        const u32 after = both(NEURON_ADD, x, wait, {B, H}), lines = reshape(scale, {B * CHOSEN, 3072});
        std::vector<u32> rows;
        for (u32 t = 0; t < B; ++t) {
            u32 mine = 0;
            const u32 xt = B > 1 ? cut(after, 0, t, 1) : after;
            for (u32 k = 0; k < CHOSEN; ++k) {
                const u32 i = t * CHOSEN + k, line = cut(lines, 0, i, 1);
                const u32 parts[] = {cut(line, 1, 0, INNER), cut(line, 1, INNER, INNER), cut(line, 1, 2 * INNER, H)};
                const auto one = eye.begin() + k * CHOSEN;
                const u32 share = dense(B > 1 ? cut(shares, 0, t, 1) : shares,
                                        constant(F16, {1, CHOSEN}, std::vector<half>(one, one + CHOSEN)), 1);
                const u32 y = expert(xt, &places[3 * i], parts, share);
                mine = k ? add(mine, y) : y;
            }
            rows.push_back(mine);
        }
        outputs.push_back(pick), outputs.push_back(copy);
        return add(sum, B > 1 ? join(rows, 0) : rows[0]);
    }

    struct Front {
        u32 residual, x, share, score;
    };
    // Everything in a layer before its experts. One layer in four has attention in place of DeltaNet.
    // WAY says which steps have a lane for each stream: 1 the first mix, 2 the sum after it, 4 the second mix, 8 the sum
    // after the experts, 16 DeltaNet's heads in four groups.
    Shape apart(u32 r) {
        Shape some;
        for (u32 k = 0; k < STREAMS; ++k)
            some.push_back(cut(r, 1, k * H, H));
        return some;
    }
    std::pair<u32, u32> mix(u32 r, const std::string &block, int bit) { return way & bit ? mix(apart(r), block) : mix(r, block); }
    u32 combine(u32 r, u32 block, u32 share, int bit) { return way & bit ? join(combine(apart(r), block, share), 1) : combine(r, block, share); }
    Front front(u32 r, bool full = false) {
        const auto [x, share] = mix(r, "attn", 1);
        Shape kept;
        u32 block = 0;
        if (full) {
            const Attention a = attention(x);
            block = a.out, kept = {a.keys[0], a.keys[1], a.values[0], a.values[1]};
        } else if (way & 16) {
            block = delta(x, kept);
        } else {
            const Delta d = delta(x);
            block = d.out, kept = d.rest();
        }
        const u32 r2 = combine(r, block, share, 2);
        const auto [y, share2] = mix(r2, "mlp", 4);
        const u32 score = dense(y, file("router", {256, H}), 256);
        outputs = kept;
        outputs.insert(outputs.begin(), {score, r2, y, share2});
        if (!access((dir + "/tap").c_str(), R_OK)) // The drafter reads the mixed stream of this layer.
            outputs.push_back(x);
        return {r2, y, share2, score};
    }

    // The front of an attention layer in two halves. Between them the CPU chooses what each token may look at, for which it needs
    // the mixed stream.
    void ask(u32 r) {
        const auto [x, share] = mix(r, "attn", 1);
        outputs = {r, x, share, dense(x, input(F16, {5 * DIM, H}), 5 * DIM)};
    }
    void look() {
        // The shares come in one row. Rows of four would take 16 bytes here, and `ask` writes them with 8.
        const u32 r = input(F16, {B, 4 * H}), x = input(F16, {B, H}), share = reshape(input(F16, {1, 4 * B}), {B, 4});
        choosy = true;
        const Attention a = attention(x);
        const u32 r2 = combine(r, a.out, share, 2);
        const auto [y, share2] = mix(r2, "mlp", 4);
        outputs = {dense(y, file("router", {256, H}), 256), r2, y, share2, a.keys[0], a.keys[1], a.values[0], a.values[1]};
    }

    // The same in lanes, with the residual's streams apart.
    void front(const Shape &r, bool full) {
        const auto [x, share] = mix(r, "attn");
        Shape kept;
        u32 block = 0;
        if (full) {
            const Attention a = attention(x);
            block = a.out, kept = {a.keys[0], a.keys[1], a.values[0], a.values[1]};
        } else if (*std::getenv("LANES") == '2') {
            const Delta d = delta(x);
            block = d.out, kept = d.rest();
        } else
            block = delta(x, kept);
        const Shape r2 = combine(r, block, share);
        const auto [y, share2] = mix(r2, "mlp");
        outputs = {dense(y, file("router", {256, H}), 256)};
        outputs.insert(outputs.end(), r2.begin(), r2.end()), outputs.insert(outputs.end(), {y, share2});
        outputs.insert(outputs.end(), kept.begin(), kept.end());
        if (!access((dir + "/tap").c_str(), R_OK))
            outputs.push_back(x);
    }

    // The n-gram embedding, added to the residual before layer 1. The CPU looks up `given` for each token. `past` holds
    // what this returned for the nine tokens before.
    u32 lately = 0;
    u32 words(u32 r) {
        const u32 given = input(F16, {B, H}), past = input(F16, {9, 4 * H});
        const u32 key = unit(reshape(packed(given, "ple.key", 4 * H), {4 * B, H}), FLOOR);
        const u32 query = mul(streams(r), file("ple.gain", {1, 4 * H}));
        const u32 like = total(mul(key, reshape(query, {4 * B, H})), 1);
        const u32 size = add(each(NEURON_ABS, like), fill({1, 1}, 1e-6f));
        const u32 gate = sigmoid(mul(like, each(NEURON_RSQRT, size))); // The sign times the root.
        const u32 value = packed(given, "ple.value", H);
        const u32 gated = matmul(reshape(gate, {B, 4, 1}), reshape(value, {B, 1, H}), false, false);
        // A gate can be so small that the constant in the norm counts.
        lately = reshape(unit(reshape(gated, {4 * B, H}), FLOOR), {B, 4 * H});
        const u32 lined = join({past, lately}, 0);
        u32 mixed = 0;
        for (u32 k = 0; k < 4; ++k) {
            const u32 part = mul(cut(lined, 0, 3 * k, B), file("ple.kernel" + std::to_string(k), {1, 4 * H}));
            mixed = k ? add(mixed, part) : part;
        }
        return add(add(r, reshape(gated, {B, 4 * H})), silu(mixed));
    }
    // From the last residual to the scores of all words, eight slices of [token, 31,040].
    void scores(u32 r) {
        const u32 x = mul(reshape(unit(reshape(r, {4 * B, H})), {B, 4 * H}), file("final.gain", {1, 4 * H}));
        const u32 low = silu(packed(x, "final.down", 256));
        const u32 hidden = reshape(total(reshape(mul(x, sigmoid(packed(low, "final.up", 4 * H))), {B, 4, H}), 1), {B, H});
        outputs = {hidden};
        for (u32 k = 0; k < 8; ++k)
            outputs.push_back(packed(hidden, "head" + std::to_string(k), 31040));
    }

    // Rotary positions: channel i turns towards i + 64. x is [row, DIM].
    u32 rotated(u32 x, u32 cosine, u32 sine) {
        std::vector<half> partner(DIM * DIM);
        for (u32 i = 0; i < DIM / 2; ++i)
            partner[i * DIM + i + DIM / 2] = -1, partner[(i + DIM / 2) * DIM + i] = 1;
        return add(mul(x, cosine), mul(dense(x, constant(F16, {DIM, DIM}, partner), DIM), sine));
    }
    // Each row of x times its own factors, plus the row before times other ones. A factor is a constant for its channel
    // plus one that x itself gave for its group of 16 channels, in `own`: 128 for the row and 128 for the one before.
    u32 two_taps(u32 x, u32 own, const std::string &base) {
        const u32 lined = join({x, join({fill({1, H}, 0), cut(x, 0, 0, B - 1)}, 0)}, 1), groups = 2 * H / 16;
        const u32 grouped = both(NEURON_MUL, reshape(lined, {B, groups, 16}), reshape(own, {B, groups, 1}), {B, groups, 16});
        const u32 sum = add(mul(lined, file(base, {1, 2 * H})), reshape(grouped, {B, 2 * H}));
        return add(cut(sum, 1, 0, H), cut(sum, 1, H, H));
    }
    // The drafter of draft.py. It reads the target's mixed streams for up to B new tokens, whose keys and values it also
    // returns for its cache of CONTEXT tokens, and gives scores for the words after `anchor`. The residual reaches 100,000,
    // which FP16 cannot hold. Only norms read it, so `h` is a sixteenth of it. The CPU and the constants see to that.
    void draft() {
        constexpr float SMALL = FLOOR / 256;
        constexpr u32 DEEP = 5, LINES = DEEP * PAIR, OWN = HEADS + PAIR, WORDS = 65536, CORES = 4;
        Shape taps, keys, values;
        for (u32 k = 0; k < DEEP; ++k)
            taps.push_back(input(F16, {B, H}));
        const u32 anchor = input(F16, {1, H}), hidden = input(F16, {PAIR, EACH * B, context + 2 * B});
        const u32 cosine = input(F16, {B * LINES, DIM}), sine = input(F16, {B * LINES, DIM});
        const u32 cosines = input(F16, {B * OWN, DIM}), sines = input(F16, {B * OWN, DIM});
        for (u32 k = 0; k < DEEP; ++k)
            keys.push_back(input(F16, {PAIR, context, DIM})), values.push_back(input(F16, {PAIR, context, DIM}));
        const u32 known = packed(unit(packed(join(taps, 1), "fc", H), FLOOR), "known", 2 * LINES * DIM);
        const auto gains = [&](const std::string &name, u32 rows) {
            const auto one = load<half>(dir + "/" + name + ".f16", rows * DIM);
            std::vector<half> all;
            for (u32 t = 0; t < B; ++t)
                all.insert(all.end(), one.begin(), one.end());
            return constant(F16, {B * rows, DIM}, all);
        };
        const u32 normal = mul(unit(reshape(cut(known, 1, 0, LINES * DIM), {B * LINES, DIM})), gains("known.gain", LINES));
        const u32 lately_k = turn(reshape(rotated(normal, cosine, sine), {B, LINES, DIM}), {1, 0, 2});
        const u32 lately_v = turn(reshape(cut(known, 1, LINES * DIM, LINES * DIM), {B, LINES, DIM}), {1, 0, 2});
        u32 h = join({anchor, constant(F16, {B - 1, H}, load<half>(dir + "/masks.f16", (B - 1) * H))}, 0);
        for (u32 n = 0; n < DEEP; ++n) {
            const std::string own = std::to_string(n) + ".";
            u32 x = mul(unit(h, SMALL), file(own + "norm1", {1, H})), mine = packed(x, own + "first", 512);
            const u32 flat = packed(two_taps(x, cut(mine, 1, 0, 256), own + "base1"), own + "qkv", (OWN + PAIR) * DIM);
            const u32 level = mul(unit(reshape(cut(flat, 1, 0, OWN * DIM), {B * OWN, DIM})), gains(own + "gain", OWN));
            const u32 turned = reshape(rotated(level, cosines, sines), {B, OWN * DIM});
            const auto by_head = [&](u32 a, u32 wide) { return turn(reshape(a, {B, PAIR, wide}), {1, 0, 2}); };
            const u32 query = reshape(by_head(cut(turned, 1, 0, HEADS * DIM), EACH * DIM), {PAIR, EACH * B, DIM});
            const u32 near_k = join({cut(lately_k, 0, PAIR * n, PAIR), by_head(cut(turned, 1, HEADS * DIM, PAIR * DIM), DIM)}, 1);
            const u32 near_v = join({cut(lately_v, 0, PAIR * n, PAIR), by_head(cut(flat, 1, OWN * DIM, PAIR * DIM), DIM)}, 1);
            const u32 score = add(join({matmul(query, keys[n], false, true), matmul(query, near_k, false, true)}, 2), hidden);
            const u32 share = real(shapes[score]);
            op(NEURON_SOFTMAX, {score, constant<half>(NEURON_FLOAT16, {}, {1})}, {share});
            const u32 seen = add(matmul(cut(share, 2, 0, context), values[n], false, false),
                                 matmul(cut(share, 2, context, 2 * B), near_v, false, false));
            const u32 read = reshape(turn(reshape(seen, {PAIR, B, EACH * DIM}), {1, 0, 2}), {B, HEADS * DIM});
            h = add(h, two_taps(packed(read, own + "out", H), cut(mine, 1, 256, 256), own + "base2"));
            x = mul(unit(h, SMALL), file(own + "norm2", {1, H})), mine = packed(x, own + "second", 512);
            x = two_taps(x, cut(mine, 1, 0, 256), own + "base3");
            const u32 inner = mul(silu(packed(x, own + "gate", 3 * H)), packed(x, own + "up", 3 * H));
            h = add(h, two_taps(packed(inner, own + "down", H), cut(mine, 1, 256, 256), own + "base4"));
        }
        const u32 last = cut(mul(unit(h, SMALL), file("norm", {1, H})), 0, 1, B - 1);
        outputs = {packed(last, "select", 256), last};
        for (u32 k = 0; k < CORES; ++k) // The list of words that a draft may use, in as many parts as there are cores.
            outputs.push_back(packed(last, "short" + std::to_string(k), WORDS / CORES));
        outputs.push_back(lately_k), outputs.push_back(lately_v);
    }

    // The networks that read a prompt do little but multiply matrices, for B tokens at once. Everything that works channel by
    // channel is left to the CPU: at this width it costs the hardware more than the matrices do. Row scales and biases of
    // the results are the CPU's work too, except where a nonlinearity follows inside the network. Those are inputs, so one
    // network serves every layer once its loads point at that layer's weights.
    u32 plain(u32 x, const std::string &name, u32 rows) {
        const u32 cols = shapes[x][1];
        return dense(x, constant(I8, {rows, cols}, load<int8_t>(dir + "/" + name + ".q4", size_t(rows) * cols), UNIT), rows);
    }
    u32 scaled(u32 x, const std::string &name, u32 rows) {
        const u32 y = plain(x, name, rows), scale = input(F16, {1, rows});
        return add(mul(y, scale), input(F16, {1, rows}));
    }
    // What B tokens read in DeltaNet's state, before they change it for each other. That is the CPU's part. First the state
    // takes in what the B tokens before them wrote, `write` times their keys. The network returns it, what the keys and then
    // the queries read in it, and the product of each of them with every key.
    void state() {
        const u32 old = input(F16, {VALUES, DIM, DIM}), left = input(F16, {VALUES, 1, 1}), write = input(F16, {VALUES, B, DIM}), last = input(F16, {KEYS, B, DIM});
        const u32 both = input(F16, {KEYS, 2 * B, DIM});
        const auto twice = [&](u32 a) { // Two value heads share a key head.
            const Shape d = shapes[a];
            const u32 flat = reshape(a, {KEYS, 1, d[1] * d[2]});
            return reshape(join({flat, flat}, 1), {VALUES, d[1], d[2]});
        };
        const u32 now = add(mul(old, left), matmul(write, twice(last), true, false));
        outputs = {now, matmul(twice(both), now, false, true), matmul(both, cut(both, 1, 0, B), false, true)};
    }
    // A whole attention layer's block for B tokens, with a cache of `context` tokens for each of the two key heads. Factors
    // that belong to a layer are inputs, and so are the places of the cache that hold a token.
    void attend() {
        constexpr u32 ALL = (LINES + PAIR + HEADS) * WIDE;
        const u32 x = input(F16, {B, H}), raw = plain(x, "attention.in", ALL);
        const u32 scale = input(F16, {1, ALL}), bias = input(F16, {1, ALL}), gain = input(F16, {1, LINES * WIDE});
        const u32 cosine = input(F16, {B, 1, WIDE}), sine = input(F16, {B, 1, WIDE}), empty = input(F16, {1, 1, context});
        Shape keys, values;
        for (Shape *some : {&keys, &values})
            for (u32 h = 0; h < PAIR; ++h)
                some->push_back(input(F16, {1, context, WIDE}));
        const u32 flat = add(mul(raw, scale), bias);
        const u32 normal = mul(reshape(unit(reshape(cut(flat, 1, 0, LINES * WIDE), {B * LINES, WIDE})), {B, LINES * WIDE}), gain);
        const Attention a = heads(flat, turned(normal, cosine, sine), keys, values, empty);
        const u32 half_rows = B > 64 ? B / 2 : B;
        for (u32 at = 0; at < B; at += half_rows)
            outputs.push_back(plain(cut(a.out, 0, at, half_rows), "attention.out", H));
        outputs.insert(outputs.end(), a.keys.begin(), a.keys.end()), outputs.insert(outputs.end(), a.values.begin(), a.values.end());
    }
    // The same in pieces, for a cache that no network can see at once. `asking` gives queries, keys, values, gates and the
    // queries by which each token chooses what it looks at. `looking` gives what each token's heads read in one stretch of the
    // cache, the best score there and its share, from which the CPU works out what each stretch counts.
    void asking() {
        constexpr u32 ALL = (LINES + PAIR + HEADS) * WIDE;
        const u32 x = input(F16, {B, H}), raw = plain(x, "attention.in", ALL);
        const u32 scale = input(F16, {1, ALL}), bias = input(F16, {1, ALL}), gain = input(F16, {1, LINES * WIDE});
        const u32 cosine = input(F16, {B, 1, WIDE}), sine = input(F16, {B, 1, WIDE}), index = input(F16, {5 * DIM, H});
        const u32 flat = add(mul(raw, scale), bias);
        const u32 normal = mul(reshape(unit(reshape(cut(flat, 1, 0, LINES * WIDE), {B * LINES, WIDE})), {B, LINES * WIDE}), gain);
        const u32 lines = turned(normal, cosine, sine);
        for (u32 h = 0; h < PAIR; ++h)
            outputs.push_back(by_head(lines, h));
        for (u32 h = 0; h < PAIR; ++h)
            outputs.push_back(reshape(cut(lines, 1, h * (EACH + 1) + EACH, 1), {1, B, WIDE}));
        for (u32 h = 0; h < PAIR; ++h)
            outputs.push_back(reshape(cut(flat, 1, (LINES + h) * WIDE, WIDE), {1, B, WIDE}));
        outputs.push_back(sigmoid(cut(flat, 1, (LINES + PAIR) * WIDE, HEADS * WIDE)));
        outputs.push_back(dense(x, index, 5 * DIM));
    }
    u32 highest(u32 a, int axis) {
        Shape dims = shapes[a];
        dims[axis] = 1;
        const u32 y = real(dims);
        op(NEURON_REDUCE_MAX, {a, integers({axis}), flag(true)}, {y});
        return y;
    }
    void looking() {
        Shape query, keys, values;
        for (u32 h = 0; h < PAIR; ++h)
            query.push_back(input(F16, {1, EACH * B, WIDE}));
        const u32 mask = input(F16, {1, B, context});
        for (Shape *some : {&keys, &values})
            for (u32 h = 0; h < PAIR; ++h)
                some->push_back(input(F16, {1, context, WIDE}));
        for (u32 h = 0; h < PAIR; ++h) {
            const u32 score = add(reshape(matmul(query[h], keys[h], false, true), {EACH, B, context}), mask), share = real(shapes[score]);
            op(NEURON_SOFTMAX, {score, constant<half>(NEURON_FLOAT16, {}, {1})}, {share});
            const Shape some{matmul(reshape(share, {1, EACH * B, context}), values[h], false, false), reshape(highest(score, 2), {1, EACH * B}), reshape(highest(share, 2), {1, EACH * B})};
            outputs.insert(outputs.end(), some.begin(), some.end());
        }
    }
    void wide_part(const std::string &name) {
        if (name == "mix") { // The gates of a mix, from its normed streams.
            outputs = {plain(silu(scaled(input(F16, {B, 4 * H}), "down", 256)), "up", 4 * H)};
        } else if (name == "delta") { // DeltaNet's projections. The last 64 rows are for beta and the decay.
            const u32 x = input(F16, {B, H});
            outputs = {plain(x, "delta.qkv", 8192), plain(x, "delta.z", 4096), dense(x, input(F16, {2 * VALUES, H}), 2 * VALUES)};
        } else if (name == "state") {
            state();
        } else if (name == "attention") {
            attend();
        } else if (name == "ask") {
            asking();
        } else if (name == "look") {
            looking();
        } else if (name == "out") { // The last matrix of either. In halves, because 128 rows of 4,096 do not fit on the chip.
            const u32 half_rows = B > 64 ? B / 2 : B;
            for (u32 at = 0; at < B; at += half_rows)
                outputs.push_back(plain(input(F16, {half_rows, 4096}), "out", H));
        } else if (name == "feed") { // The scores of this layer's router and of the next one's, and the shared expert.
            const u32 x = input(F16, {B, H});
            const u32 gate = silu(scaled(x, "shared.gate", INNER)), up = scaled(x, "shared.up", INNER);
            outputs = {dense(x, input(F16, {512, H}), 512), plain(mul(gate, up), "shared.down", H)};
        } else if (name.rfind("experts:", 0) == 0) { // Slots with an expert each. "32x8+16x16" is 32 slots of 8 rows and 16 of 16.
            Shape rows;
            u32 total = 0;
            for (const char *p = name.c_str() + 8; *p; p += *p == '+') {
                char *next = nullptr;
                const u32 count = std::strtoul(p, &next, 10), each = std::strtoul(next + 1, &next, 10);
                rows.insert(rows.end(), count, each), total += count * each, p = next;
            }
            const u32 n = rows.size(), all = input(F16, {total, H});
            std::vector<u32> scales, w;
            for (u32 k = 0; k < 2 * n; ++k)
                scales.push_back(input(F16, {1, INNER}));
            for (u32 k = 0; k < 3 * n; ++k)
                w.push_back(weights(k % 3, k));
            Shape out;
            for (u32 k = 0, at = 0; k < n; at += rows[k++]) {
                const u32 x = cut(all, 0, at, rows[k]);
                const u32 gate = mul(dense(x, w[3 * k], INNER), scales[2 * k]), up = mul(dense(x, w[3 * k + 1], INNER), scales[2 * k + 1]);
                out.push_back(dense(mul(silu(gate), up), w[3 * k + 2], H));
            }
            outputs = {join(out, 0)};
        } else if (name == "grams") { // Both matrices of the n-gram embedding.
            const u32 x = input(F16, {B, H});
            outputs = {plain(x, "ple.key", 4 * H), plain(x, "ple.value", H)};
        } else if (name == "taps") { // What the drafter makes of the target's streams, in two steps.
            outputs = {plain(input(F16, {B, 5 * H}), "fc", H)};
        } else if (name == "known") {
            outputs = {plain(input(F16, {B, H}), "known", 20 * DIM)};
        } else
            std::printf("FAIL unknown part\n"), _exit(2);
    }

    void build(const std::string &part) {
        if (part.rfind("wide:", 0) == 0)
            wide_part(part.substr(5));
        else if (part == "draft")
            draft();
        else if (part == "nothing") {
            const u32 x = input(F16, {B, H});
            outputs = {mul(x, fill({1, H}, 2))};
        } else if (part == "mix") {
            const u32 r = input(F16, {B, 4 * H}), block = input(F16, {B, H});
            const auto [x, share] = mix(r, "attn");
            outputs = {x, combine(r, block, share)};
        } else if (part == "lanes") { // The same with every stream on its own.
            Shape r;
            for (u32 k = 0; k < STREAMS; ++k)
                r.push_back(input(F16, {B, H}));
            const u32 block = input(F16, {B, H});
            const auto [x, share] = mix(r, "attn");
            outputs = combine(r, block, share);
            outputs.push_back(x);
        } else if (part == "project") {
            u32 z = 0;
            const u32 q = project(input(F16, {B, H}), z);
            outputs = {q, z};
        } else if (part == "head") {
            outputs = {packed(input(F16, {B, H}), "head", 32768)};
        } else if (part == "recur") {
            const u32 x = input(F16, {B, H}), state = input(F16, {VALUES, DIM, DIM});
            const u32 before = input(F16, {3, 8192}), flat = input(F16, {B, 8192});
            const Delta d = recur(x, flat, state, before);
            outputs = d.rest();
            outputs.insert(outputs.begin(), d.out);
        } else if (part == "delta") {
            const Delta d = delta(input(F16, {B, H}));
            outputs = d.rest();
            outputs.insert(outputs.begin(), d.out);
        } else if (part == "attention" || part == "steps") {
            const Attention a = attention(input(F16, {B, H}));
            outputs = {a.out, a.keys[0], a.keys[1], a.values[0], a.values[1]};
            if (part == "steps")
                outputs.insert(outputs.end(), steps.begin(), steps.end());
        } else if (part == "looks") {
            look();
        } else if (part == "front" || part == "full") {
            front(input(F16, {B, 4 * H}), part == "full");
        } else if (part.rfind("whole", 0) == 0) {
            const int layers = part.size() > 6 ? std::atoi(part.c_str() + 6) : 1;
            u32 x = input(F16, {B, 4 * H});
            Shape all;
            for (int l = 0; l < layers; ++l) {
                const auto [r2, y, share2, score] = front(x);
                outputs.erase(outputs.begin() + 1, outputs.begin() + 4); // These go to the experts here.
                x = combine(r2, picked(y, score), share2);
                all.insert(all.end(), outputs.begin(), outputs.end());
            }
            outputs = all;
            outputs.insert(outputs.begin(), x);
        } else if (part.rfind("experts:", 0) == 0 || part.rfind("step:", 0) == 0 || part.rfind("turn:", 0) == 0 ||
                   part.rfind("asks:", 0) == 0 || part.rfind("words:", 0) == 0 || part.rfind("last:", 0) == 0) {
            const u32 n = u32(std::atoi(part.c_str() + part.find(':') + 1));
            if (std::getenv("LANES") && (part[0] == 's' || part[0] == 't')) {
                Shape r;
                const bool one = *std::getenv("LANES") >= '3'; // The residual is one tensor outside.
                const u32 all = one ? input(F16, {B, STREAMS * H}) : 0;
                for (u32 k = 0; k < STREAMS; ++k)
                    r.push_back(one ? cut(all, 1, k * H, H) : input(F16, {B, H}));
                const u32 x = input(F16, {B, H}), share = input(F16, {B, 4});
                front(combine(r, chosen(x, n), share), part[0] == 't');
                if (one)
                    outputs[1] = join({outputs[1], outputs[2], outputs[3], outputs[4]}, 1), outputs.erase(outputs.begin() + 2, outputs.begin() + 5);
                return close();
            }
            const u32 r = input(F16, {B, 4 * H}), x = input(F16, {B, H}), share = input(F16, {B, 4});
            const u32 out = combine(r, chosen(x, n), share, 8);
            if (part[0] == 'e')
                outputs = {out};
            else if (part[0] == 'a')
                ask(out);
            else if (part[0] == 'l')
                scores(out);
            else if (part[0] == 'w')
                front(words(out)), outputs.push_back(lately);
            else
                front(out, part[0] == 't');
        } else
            std::printf("FAIL unknown part\n"), _exit(2);
        close();
    }
    void close() {
        // The API reports too large a size for an output whose first dimension is not 1.
        for (u32 &o : outputs)
            if (shapes[o][0] != 1 && shapes[o].size() < 4) {
                Shape dims = shapes[o];
                dims.insert(dims.begin(), 1);
                o = reshape(o, dims);
            }
        finish();
    }
};

static void run(const char *path, const char *plan, int rounds) {
    Session s(path, plan);
    std::vector<double> times;
    for (int r = 0; r < rounds; ++r)
        times.push_back(s.compute());
    s.fill(false);
    s.compute();
    s.save("wb");
    report(path, times);
}

// Other experts from the bank in every run. CHOICE is described in session.h.
static void swap(const char *path, const char *plan, const char *choice, int rounds) {
    const Choice c(choice);
    const auto scales = load<char>("table.bin", c.experts * 6144);
    Session s(path, plan);
    s.compute();
    Loads loads(s, c);
    std::vector<Loads::Part> parts(3 * c.experts);
    for (u32 e = 0; e < c.experts; ++e)
        loads.placed(c.offset + e * 27, &parts[3 * e]);
    const auto write = [&](const u32 *who) {
        char *now = s.buffers["now.bin"]->lock();
        for (u32 k = 0; k < c.slots; ++k)
            std::memcpy(now + k * 6144, &scales[who[k] * 6144], 6144);
        s.buffers["now.bin"]->unlock();
        loads.write([&](u32 slot) { return &parts[3 * who[slot]]; });
    };
    std::vector<double> plain, writing, running;
    for (int r = 0; r < rounds; ++r)
        plain.push_back(s.compute());
    for (int r = 0; r < rounds; ++r) {
        const double start = now();
        write(c.pick + r % c.checks * c.slots);
        writing.push_back(now() - start);
        running.push_back(s.compute());
    }
    for (u32 r = 0; r < c.checks; ++r) {
        for (const auto &e : s.entries)
            if (!e.in)
                std::memset(s.buffers[e.file]->lock(), 0x55, s.buffers[e.file]->size), s.buffers[e.file]->unlock();
        write(c.pick + r * c.slots);
        s.compute();
        s.save(r ? "ab" : "wb");
    }
    report("fixed experts", plain), report("choosing", writing), report("then running", running);
}

// S = S * exp(-2 * sum of rates) + sum of u_t k_t' * exp(-2 * later rates), for one head and the accepted tokens.
static void advance(half *state, const half *update, const half *key, const half *rate, u32 tokens) {
    float left[8], later = 0;
    for (u32 t = tokens; t-- > 0; later += rate[t])
        left[t] = std::exp(-2 * later);
    const float32x4_t lost = vdupq_n_f32(std::expm1(-2 * later));
    float keys[8][DIM];
    for (u32 t = 0; t < tokens; ++t)
        for (u32 i = 0; i < DIM; ++i)
            keys[t][i] = key[t * DIM + i];
    for (u32 j = 0; j < DIM; ++j, state += DIM) {
        float32x4_t u[8];
        for (u32 t = 0; t < tokens; ++t)
            u[t] = vdupq_n_f32(update[t * DIM + j] * left[t]);
        for (u32 i = 0; i < DIM; i += 8) {
            const float16x8_t s = vld1q_f16(state + i);
            float32x4_t a = vcvt_f32_f16(vget_low_f16(s)), b = vcvt_high_f32_f16(s);
            a = vfmaq_f32(a, a, lost), b = vfmaq_f32(b, b, lost);
            for (u32 t = 0; t < tokens; ++t)
                a = vfmaq_f32(a, u[t], vld1q_f32(keys[t] + i)), b = vfmaq_f32(b, u[t], vld1q_f32(keys[t] + i + 4));
            vst1q_f16(state + i, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
        }
    }
}
// Time the state update of 30 layers in buffers like the NPU's, and save one result to check.
static void commit(u32 tokens, u32 threads, int rounds, const std::string &tag) {
    constexpr u32 LAYERS = 30;
    constexpr size_t HEAD = DIM * DIM;
    const auto state = load<half>(tag + ".state", VALUES * HEAD), u = load<half>(tag + ".update.out", VALUES * tokens * DIM),
               k = load<half>(tag + ".key.out", VALUES * tokens * DIM);
    const u32 wide = tokens > 1 ? (tokens + 3) / 4 * 4 : 1; // Rows of the rates are padded to eight bytes.
    const auto rate = load<half>(tag + ".rate.out", VALUES * wide);
    std::vector<Buffer *> buffers;
    for (u32 l = 0; l < LAYERS; ++l)
        buffers.push_back(new Buffer(state.size() * 2)), buffers[l]->put(state.data(), state.size() * 2);
    std::vector<double> times;
    for (int r = 0; r < rounds; ++r) {
        if (r == rounds - 1)
            buffers[0]->put(state.data(), state.size() * 2);
        std::atomic<u32> job{0};
        const double start = now();
        std::vector<half *> p;
        for (Buffer *b : buffers)
            p.push_back(reinterpret_cast<half *>(b->lock()));
        std::vector<std::thread> pool;
        const auto work = [&] {
            for (u32 i; (i = job++) < LAYERS * VALUES;) {
                const u32 h = i % VALUES;
                advance(p[i / VALUES] + h * HEAD, &u[h * tokens * DIM], &k[h * tokens * DIM], &rate[h * wide], tokens);
            }
        };
        for (u32 n = 1; n < threads; ++n)
            pool.emplace_back(work);
        work();
        for (auto &w : pool)
            w.join();
        for (Buffer *b : buffers)
            b->unlock();
        times.push_back(now() - start);
    }
    FILE *f = std::fopen((tag + ".state.out").c_str(), "wb");
    std::fwrite(buffers[0]->lock(), 1, state.size() * 2, f), std::fclose(f);
    std::sort(times.begin(), times.end());
    std::printf("CPU state update, %u layers, %u tokens, %u threads: median %.0f, best %.0f us (n=%d)\n", LAYERS, tokens, threads,
                times[times.size() / 2], times[0], rounds);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string mode = argc > 1 ? argv[1] : "";
    if ((mode == "make" || mode == "fixed" || mode == "compact" || mode == "ask") && argc == 6) {
        Layer g(argv[4], u32(std::atoi(argv[3])), mode == "fixed");
        g.compact = mode == "compact";
        if (const char *length = std::getenv("CONTEXT"))
            g.context = u32(std::atoi(length));
        try {
            g.build(argv[2]);
        } catch (Layer::Cut) { // Everything that nothing has read yet becomes an output.
            Shape in, out;
            for (u32 i : g.inputs)
                if (g.used.count(i))
                    in.push_back(i);
            for (u32 i : g.made)
                if (!g.used.count(i))
                    out.push_back(i);
            g.inputs = in, g.outputs = out, g.close();
        }
        if (mode == "ask")
            g.support();
        else {
            double took = 0;
            const auto net = g.compile(&took, std::getenv("OPTIONS") ? std::getenv("OPTIONS") : g.compact ? "--mdla3-wt-pruned" : nullptr);
            FILE *f = std::fopen(argv[5], "wb");
            if (!f || std::fwrite(net.data(), 1, net.size(), f) != net.size() || std::fclose(f))
                std::printf("FAIL cannot write %s\n", argv[5]), _exit(1);
            std::printf("%s %s tokens: compiled in %.0f ms, %zu bytes\n", argv[2], argv[3], took / 1e3, net.size());
        }
    } else if (mode == "run" && argc == 5)
        run(argv[2], argv[3], std::atoi(argv[4]));
    else if (mode == "swap" && argc == 6)
        swap(argv[2], argv[3], argv[4], std::atoi(argv[5]));
    else if (mode == "commit" && argc == 6)
        commit(u32(std::atoi(argv[2])), u32(std::atoi(argv[3])), std::atoi(argv[4]), argv[5]);
    else
        return std::printf("usage: layer make|fixed|ask PART TOKENS DIR NET, layer run NET PLAN ROUNDS, or layer commit TOKENS THREADS ROUNDS TAG\n"), 2;
    std::fflush(stdout);
    _exit(0);
}
