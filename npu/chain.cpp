// Run many expert layers in one submission, with the NPU choosing its own experts, and compare that with
// one submission per layer where the CPU chooses.
// usage: chain make LAYERS NET     compile a network whose INT4 expert weights arrive at run time
//        chain fixed LAYERS NET    compile the same graph with constant weights, for rebind.py
//        chain run LAYERS NET OUT  time a repaired network and save results for chain.py to check
// LAYERS 0 means the single-layer network for the CPU's choice. `run 0` then steps it through 40 layers.
//
// A layer is: router on the matrix unit, TOPK and GATHER on the vector unit, six experts on the matrix unit.
// GATHER does not take INT4, so it copies packed INT4 as plain bytes into `slots`. The matrix unit reads the
// same memory as INT4 weights. The compiler cannot see that link, so a slice of the copied bytes, scaled to
// almost nothing, is added to the experts' input. That makes the matrix program wait for the copy.
#include "graph.h"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <dirent.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>

constexpr u32 HIDDEN = 2048, INNER = 512, BANK = 48, CHOSEN = 6, DEPTH = 40, SAVED = 6;
constexpr size_t TILE = 512 << 10, EXPERT = 3 * TILE;
constexpr float UP = 0.005f, DOWN = 0.01f, ALMOST_NOTHING = 1e-7f;
static uint64_t mix(uint64_t i) {
    uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}
// Random numbers in steps of 1 / scale, the same ones chain.py makes.
static std::vector<half> noise(uint64_t seed, size_t n, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = half((int(mix((seed << 40) + i) % 2001) - 1000) / scale);
    return v;
}
static std::vector<half> router(u32 layer) { return noise(layer + 1, BANK * HIDDEN, 20000); }

// Weights for the chosen experts: gate, up and down for each place.
static std::vector<Shape> slots(Graph &g, bool fixed) {
    std::vector<Shape> w(3);
    for (u32 k = 0; k < CHOSEN; ++k)
        for (u32 j = 0; j < 3; ++j) {
            const Shape dims = j == 2 ? Shape{HIDDEN, INNER} : Shape{INNER, HIDDEN};
            const float scale = j == 2 ? DOWN : UP;
            if (fixed) {
                std::vector<int8_t> v(HIDDEN * INNER);
                for (size_t i = 0; i < v.size(); ++i)
                    v[i] = int8_t(mix((uint64_t(77 + 3 * k + j) << 40) + i) % 15) - 7;
                w[j].push_back(g.constant(I4, dims, v, scale));
            } else {
                w[j].push_back(g.tensor(I4, dims, scale));
                g.inputs.push_back(w[j][k]);
            }
        }
    return w;
}
// x plus the experts' outputs, each weighted by its share. Weighting the 512 hidden values is the cheapest.
static u32 experts(Graph &g, u32 x, u32 bounded, const std::vector<Shape> &w, const Shape &share) {
    u32 sum = 0;
    for (u32 k = 0; k < CHOSEN; ++k) {
        const u32 gate = g.dense(bounded, w[0][k], INNER), up = g.dense(bounded, w[1][k], INNER);
        const u32 hidden = g.mul(g.mul(g.silu(gate), up), share[k]);
        const u32 y = g.dense(hidden, w[2][k], HIDDEN);
        sum = k ? g.add(sum, y) : y;
    }
    return g.add(x, sum);
}

static void chain(Graph &g, u32 layers, bool fixed) {
    u32 x = g.real({1, HIDDEN});
    const u32 bank = g.tensor(I8, {BANK, 1536, 1024}, ALMOST_NOTHING);
    g.inputs = {x, bank};
    const auto w = slots(g, fixed);
    Shape picks, copies;
    std::vector<half> eye(CHOSEN * CHOSEN);
    for (u32 k = 0; k < CHOSEN; ++k)
        eye[k * CHOSEN + k] = 1;
    for (u32 l = 0; l < layers; ++l) {
        // Bounded inputs, as a norm would give. Without them 40 layers of random weights overflow.
        const u32 bounded = g.each(NEURON_TANH, x);
        const u32 scores = g.dense(bounded, g.constant(F16, {BANK, HIDDEN}, router(l)), BANK);
        const u32 best = g.real({1, CHOSEN}), pick = g.tensor(I32, {1, CHOSEN});
        g.op(NEURON_TOPK_V2, {scores, g.integer(CHOSEN)}, {best, pick});
        // The compiler aborts if another vector operation follows TOPK's scores, so pass them through the matrix unit.
        const u32 through = g.dense(best, g.constant(F16, {CHOSEN, CHOSEN}, eye), CHOSEN), shares = g.real({1, CHOSEN});
        g.op(NEURON_SOFTMAX, {through, g.constant<half>(NEURON_FLOAT16, {}, {1})}, {shares});
        Shape share;
        for (u32 k = 0; k < CHOSEN; ++k) {
            const auto row = eye.begin() + k * CHOSEN;
            share.push_back(g.dense(shares, g.constant(F16, {1, CHOSEN}, std::vector<half>(row, row + CHOSEN)), 1));
        }
        const u32 copy = g.tensor(I8, {1, CHOSEN, 1536, 1024}, ALMOST_NOTHING);
        g.op(NEURON_GATHER, {bank, g.integer(0), pick}, {copy});
        const u32 cut = g.tensor(I8, {1, 1, 2, 1024}, ALMOST_NOTHING), flat = g.tensor(I8, {1, HIDDEN}, ALMOST_NOTHING);
        g.op(NEURON_STRIDED_SLICE,
             {copy, g.integers({0, int(CHOSEN) - 1, 1534, 0}), g.integers({1, int(CHOSEN), 1536, 1024}),
              g.integers({1, 1, 1, 1}), g.integer(0), g.integer(0), g.integer(0)},
             {cut});
        g.op(NEURON_RESHAPE, {cut, g.integers({1, int(HIDDEN)})}, {flat});
        const u32 after = g.add(bounded, g.each(NEURON_DEQUANTIZE, flat));
        x = experts(g, x, after, w, share);
        picks.push_back(pick), copies.push_back(copy);
    }
    g.outputs = {x};
    g.outputs.insert(g.outputs.end(), picks.begin(), picks.end());
    g.outputs.insert(g.outputs.end(), copies.begin(), copies.end());
}
// One layer for the CPU's choice. It also bounds its result, so the CPU only has to score and choose.
static void step(Graph &g, bool fixed) {
    const u32 x = g.real({1, HIDDEN}), bounded = g.real({1, HIDDEN});
    g.inputs = {x, bounded};
    Shape share;
    for (u32 k = 0; k < CHOSEN; ++k)
        share.push_back(g.real({1, 1})), g.inputs.push_back(share[k]);
    const u32 y = experts(g, x, bounded, slots(g, fixed), share);
    g.outputs = {y, g.each(NEURON_TANH, y)};
}

static void make(u32 layers, bool fixed, const char *path) {
    Graph g;
    layers ? chain(g, layers, fixed) : step(g, fixed);
    g.finish();
    double took = 0;
    const std::vector<char> net = g.compile(&took);
    FILE *f = std::fopen(path, "wb");
    if (!f || std::fwrite(net.data(), 1, net.size(), f) != net.size() || std::fclose(f))
        std::printf("FAIL cannot write %s\n", path), _exit(1);
    std::printf("%s: %u layers compiled in %.0f ms, %zu bytes\n", path, layers, took / 1e3, net.size());
}

// The live command list of a program whose experts were bound `stride` bytes apart. See selection.cpp.
struct Commands {
    u32 *list = nullptr, base = 0;
    int fd = -1;
    std::vector<int> where;
    static u32 offset(size_t expert, u32 j) { return u32((expert * EXPERT + j * TILE) >> 5); }
    void sync(uint64_t flags) {
        dma_buf_sync s{flags | DMA_BUF_SYNC_RW};
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
    }
    bool find(u32 stride) {
        DIR *d = opendir("/proc/self/fd");
        while (dirent *e = readdir(d)) {
            char name[256];
            const ssize_t n = readlinkat(dirfd(d), e->d_name, name, 255);
            if (n <= 0 || (name[n] = 0, !std::strstr(name, "APUCB0")))
                continue;
            const int f = std::atoi(e->d_name);
            const size_t bytes = lseek(f, 0, SEEK_END);
            void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
            if (p == MAP_FAILED)
                continue;
            auto *w = static_cast<u32 *>(p);
            std::vector<int> loads;
            for (size_t i = 0; i + 44 < bytes / 4; ++i)
                if (w[i] >> 24 == 0xA5 && (w[i] & 0xFFF) == (2 << 7 | 43))
                    loads.push_back(int(i) + 26), i += 43;
            for (int first : loads) {
                // Every expert must have exactly one load at its offset from this base.
                std::vector<int> found;
                for (u32 k = 0; k < CHOSEN; ++k)
                    for (u32 j = 0; j < 3; ++j)
                        for (int i : loads)
                            if (w[i] - w[first] == offset(k * stride, j))
                                found.push_back(i);
                if (w[first] && found.size() == 3 * CHOSEN) {
                    list = w, base = w[first], fd = f, where = found;
                    closedir(d);
                    return true;
                }
            }
            munmap(p, bytes);
        }
        closedir(d);
        return false;
    }
    void write(const int *pick) {
        sync(DMA_BUF_SYNC_START);
        for (u32 i = 0; i < 3 * CHOSEN; ++i)
            list[where[i]] = base + offset(pick[i / 3], i % 3);
        sync(DMA_BUF_SYNC_END);
    }
};

// What a CPU does for each layer: score 48 experts, take the best six, and turn their scores into shares.
static void choose(const std::vector<half> &weights, const half *x, int *pick, half *share) {
    float score[BANK];
    for (u32 e = 0; e < BANK; ++e) {
        float32x4_t sum[4] = {};
        for (u32 i = 0; i < HIDDEN; i += 16) {
            const float16x8_t a = vld1q_f16(&weights[e * HIDDEN + i]), b = vld1q_f16(&weights[e * HIDDEN + i + 8]);
            const float16x8_t p = vld1q_f16(x + i), q = vld1q_f16(x + i + 8);
            sum[0] = vfmaq_f32(sum[0], vcvt_f32_f16(vget_low_f16(a)), vcvt_f32_f16(vget_low_f16(p)));
            sum[1] = vfmaq_f32(sum[1], vcvt_high_f32_f16(a), vcvt_high_f32_f16(p));
            sum[2] = vfmaq_f32(sum[2], vcvt_f32_f16(vget_low_f16(b)), vcvt_f32_f16(vget_low_f16(q)));
            sum[3] = vfmaq_f32(sum[3], vcvt_high_f32_f16(b), vcvt_high_f32_f16(q));
        }
        score[e] = vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
    }
    int order[BANK];
    for (u32 e = 0; e < BANK; ++e)
        order[e] = int(e);
    std::partial_sort(order, order + CHOSEN, order + BANK, [&](int a, int b) { return score[a] > score[b]; });
    float total = 0, raised[CHOSEN];
    for (u32 k = 0; k < CHOSEN; ++k)
        total += raised[k] = std::exp(score[order[k]] - score[order[0]]);
    for (u32 k = 0; k < CHOSEN; ++k)
        pick[k] = order[k], share[k] = half(raised[k] / total);
}

static void run(u32 layers, const char *path, const char *out) {
    std::vector<char> net;
    if (FILE *f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END), net.resize(std::ftell(f)), std::rewind(f);
        if (std::fread(net.data(), 1, net.size(), f) != net.size())
            net.clear();
        std::fclose(f);
    }
    NeuronModel *model = nullptr;
    NeuronCompilation *c = nullptr;
    NeuronExecution *go = nullptr;
    TRY(NeuronModel_restoreFromCompiledNetwork(&model, &c, net.data(), net.size()));
    TRY(NeuronExecution_create(c, &go));
    TRY(NeuronExecution_setCacheFlushHint(go, 3));
    TRY(NeuronExecution_setBoostHint(go, 100));
    TRY(NeuronExecution_setQosByKind(go, NEURON_QOS_KIND_SYSTEM_SCENARIO_HINT,
                                     NEURON_SYSTEM_SCENARIO_HINT_PERFORMANCE));
    const u32 depth = layers ? layers : DEPTH;
    constexpr size_t PAGE = 4096, WIDTH = HIDDEN * sizeof(half);
    // One more tile at the end, because the API sizes an INT4 input at twice its real length.
    Buffer x(PAGE), y(PAGE), z(PAGE), share(PAGE * CHOSEN), picks(PAGE * depth), bank(BANK * EXPERT + TILE),
        copy(CHOSEN * EXPERT + TILE);
    auto *w = reinterpret_cast<uint64_t *>(bank.lock());
    for (size_t i = 0; i < bank.size / 8; ++i)
        w[i] = mix(i);
    bank.unlock();
    auto in = [&](u32 i, Buffer &b, size_t at, size_t bytes) {
        TRY(NeuronExecution_setInputFromMemory(go, i, nullptr, b.memory, at, bytes));
    };
    auto to = [&](u32 i, Buffer &b, size_t at, size_t bytes) {
        TRY(NeuronExecution_setOutputFromMemory(go, i, nullptr, b.memory, at, bytes));
    };
    auto padded = [&](u32 i, bool input) {
        size_t n = 0;
        TRY(input ? NeuronCompilation_getInputPaddedSize(c, i, &n) : NeuronCompilation_getOutputPaddedSize(c, i, &n));
        if (n > PAGE)
            std::printf("FAIL %zu bytes do not fit a page\n", n), _exit(1);
        return n;
    };
    constexpr u32 APART = 4; // Bind experts 0, 4, 8... first, so that every address is distinct.
    in(0, x, 0, padded(0, true)), to(0, y, 0, padded(0, false));
    if (layers)
        in(1, bank, 0, BANK * EXPERT);
    else {
        in(1, z, 0, padded(1, true)), to(1, z, 0, padded(1, false));
        for (u32 k = 0; k < CHOSEN; ++k)
            in(2 + k, share, k * PAGE, padded(2 + k, true));
    }
    for (u32 k = 0; k < CHOSEN; ++k)
        for (u32 j = 0; j < 3; ++j)
            in((layers ? 2 : 2 + CHOSEN) + 3 * k + j, layers ? copy : bank,
               k * (layers ? 1 : APART) * EXPERT + j * TILE, 2 * TILE);
    for (u32 l = 0; l < layers; ++l)
        to(1 + l, picks, l * PAGE, padded(1 + l, false)), to(1 + layers + l, copy, 0, CHOSEN * EXPERT);
    std::vector<std::vector<half>> routers;
    for (u32 l = 0; l < depth && !layers; ++l)
        routers.push_back(router(l));
    TRY(NeuronExecution_compute(go));
    Commands commands;
    if (!layers && !commands.find(APART))
        std::printf("FAIL no command list matches the bound offsets\n"), _exit(1);

    FILE *f = std::fopen(out, "wb");
    if (!f)
        _exit(1);
    const u32 head[] = {SAVED, depth};
    std::fwrite(head, 4, 2, f);
    std::vector<double> times;
    double cpu = 0;
    rusage before{}, after{};
    const u32 rounds = depth > 16 ? 100 : 200, warm = 10;
    std::vector<int> chosen(depth * CHOSEN);
    int serial = 0;
    for (u32 r = 0; r < rounds; ++r) {
        // A new input every time, so the choices change from run to run.
        std::vector<half> v = noise(1000 + r, HIDDEN, 600), bounded(HIDDEN);
        for (u32 i = 0; i < HIDDEN; ++i)
            bounded[i] = half(std::tanh(float(v[i])));
        x.put(v.data(), WIDTH);
        if (layers)
            std::memset(copy.lock(), 0x33, copy.size), copy.unlock();
        if (r == warm)
            getrusage(RUSAGE_SELF, &before), cpu = 0;
        const double start = now();
        if (layers) {
            TRY(NeuronExecution_compute(go));
        } else {
            for (u32 l = 0; l < depth; ++l) {
                const double a = now();
                half s[CHOSEN];
                choose(routers[l], bounded.data(), &chosen[l * CHOSEN], s);
                z.put(bounded.data(), WIDTH);
                char *p = share.lock();
                for (u32 k = 0; k < CHOSEN; ++k)
                    std::memcpy(p + k * PAGE, &s[k], sizeof(half));
                share.unlock();
                commands.write(&chosen[l * CHOSEN]);
                TRY(NeuronExecution_setBoostHint(go, ++serial & 1 ? 99 : 100));
                const double b = now();
                TRY(NeuronExecution_compute(go));
                const double e = now();
                y.get(v.data(), WIDTH), z.get(bounded.data(), WIDTH), x.put(v.data(), WIDTH);
                cpu += b - a + now() - e;
            }
        }
        times.push_back(now() - start);
        if (r < SAVED) {
            y.get(v.data(), WIDTH);
            for (u32 l = 0; l < layers; ++l)
                picks.get(&chosen[l * CHOSEN], 4 * CHOSEN, l * PAGE);
            std::fwrite(v.data(), 1, WIDTH, f), std::fwrite(chosen.data(), 4, chosen.size(), f);
        }
    }
    getrusage(RUSAGE_SELF, &after);
    std::fclose(f);
    std::sort(times.begin(), times.end());
    const double middle = times[times.size() / 2], each = 1.0 / (rounds - warm);
    auto seconds = [](const timeval &t) { return t.tv_sec * 1e6 + t.tv_usec; };
    const double busy = seconds(after.ru_utime) + seconds(after.ru_stime) - seconds(before.ru_utime) - seconds(before.ru_stime);
    std::printf("%s: %u layers, %s chooses: median %.0f, quartiles %.0f and %.0f, best %.0f us (n=%zu), %.0f per layer, "
                "%.0f waits per run\n",
                path, depth, layers ? "the NPU" : "the CPU", middle, times[times.size() / 4], times[times.size() * 3 / 4],
                times[0], times.size(), middle / depth, (after.ru_nvcsw - before.ru_nvcsw) * each);
    if (!layers)
        std::printf("    of which the CPU's own part %.0f us\n", cpu * each);
    std::printf("    CPU time of our process %.0f us per run, including making the input\n", busy * each);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string mode = argc > 3 ? argv[1] : "";
    if (mode == "make" || mode == "fixed")
        make(std::atoi(argv[2]), mode == "fixed", argv[3]);
    else if (mode == "run" && argc > 4)
        run(std::atoi(argv[2]), argv[3], argv[4]);
    else
        return std::printf("usage: chain make|fixed LAYERS NET, or chain run LAYERS NET OUT\n"), 2;
    // The runtime does not release everything cleanly. The process is done, so leave it to the kernel.
    std::fflush(stdout);
    _exit(0);
}
