// Reads a prompt many tokens at a time, all of them through one layer and then through the next. Included by chat.cpp.
//
// A pass of the networks that write a reply takes four tokens and reads every weight anew, so a token of a prompt cost as much
// as one of a reply. The networks of prompt.py take a lot of 128 tokens, and an expert serves up to 64 at once. Missing experts
// are read once for the whole prompt. The NPU multiplies matrices. What works channel by channel is slow there, so norms,
// gates and sums are the CPU's work. DeltaNet is split: the NPU reads and changes its state for a lot at once, and the CPU
// works out what the lot's tokens change for each other, in matrix.h.
//
// The wide networks have no weights of their own that count. They point at those that the usual networks hold, so one of each
// serves all layers. Those for experts are not even loaded. The networks for replies are idle meanwhile and run them, see
// steps.h, because every loaded network that sees all experts costs 60 MB.
//
// Settings in the environment: LOTS=0 reads a prompt with the networks for replies, WIDTH tokens at a time. TEAM are the cores of the threads that
// help, as digits, and LAUNCH the core of the one that starts the NPU. UNIT is how many threads share the CPU's matrix unit.
// REST=0 lets threads wait in a loop, which is faster and hotter. NETS=1 prints what each network took, and LINE=N what
// happened when, for 36 ms from about layer N on. BLANK=1 clears the rows that a run for experts does not use. What they hold
// changes the others in their last digit, so two versions of this program give the same results only with it.
#pragma once
#include "matrix.h"

constexpr u32 LOT = 128, STREAMS = 4, FLAT = 8192;
enum Matrix { ATTN_DOWN, ATTN_UP, MLP_DOWN, MLP_UP, IN, Z, OUT, SHARED_GATE, SHARED_UP, SHARED_DOWN, MATRICES };

// Let the core rest until somebody writes to `v`, if that still holds `seen`. It may also return for no reason, and does so
// at least every 0.1 ms. Waiting in a plain loop would heat the phone as much as work does.
static bool resting = true;
template <class T> static void rest_while(const std::atomic<T> &v, T seen) {
    static_assert(sizeof v == sizeof(T));
    if (!resting)
        __builtin_arm_yield();
    else if (__builtin_arm_ldaex(const_cast<T *>(reinterpret_cast<const T *>(&v))) == seen)
        __builtin_arm_wfe();
    else
        __builtin_arm_clrex();
}
static void stay_on(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (sched_setaffinity(0, sizeof set, &set))
        std::printf("cannot stay on core %d\n", core);
}
// Threads that share out numbered jobs and start within a microsecond, because they do not sleep while `on`.
class Team {
    std::vector<std::thread> threads;
    alignas(64) std::atomic<uint64_t> ticket{0}; // How many jobs there are, and the next one.
    alignas(64) std::atomic<u32> left{0};
    alignas(64) std::atomic<bool> on{false};
    const std::function<void(u32)> *work = nullptr;
    int core[8]; // of each thread, or -1 if it has nothing to do in this prompt
    int policy = 1;
    static constexpr u32 SOON = 2000;

    bool take() {
        uint64_t t = ticket.load(std::memory_order_relaxed);
        if (u32(t) >= t >> 32)
            return false;
        t = ticket.fetch_add(1, std::memory_order_acq_rel);
        if (u32(t) >= t >> 32)
            return false;
        (*work)(u32(t)), left.fetch_sub(1, std::memory_order_acq_rel);
        return true;
    }

  public:
    explicit Team(u32 n) {
        for (u32 i = 0; i < n; ++i)
            threads.emplace_back([this, i] {
                for (int last = -1;;) {
                    on.wait(false);
                    if (const int mine = core[i]; mine >= 0 && mine != last)
                        stay_on(mine), last = mine;
                    sched_param none{};
                    sched_setscheduler(0, policy == 1 ? SCHED_IDLE : SCHED_OTHER, &none);
                    setpriority(PRIO_PROCESS, gettid(), policy > 1 ? policy : 0);
                    for (u32 idle = 0; on.load(std::memory_order_relaxed);)
                        if (core[i] < 0)
                            usleep(1000);
                        else if (const uint64_t t = ticket.load(std::memory_order_relaxed); take())
                            idle = 0;
                        else if (++idle < SOON) // The next jobs often follow at once.
                            __builtin_arm_yield();
                        else
                            rest_while(ticket, t);
                }
            });
    }
    // The threads' cores as digits. Leave some to Android, or the NPU's driver waits for them after every run.
    void wake(const char *cores) {
        for (u32 i = 0, n = std::strlen(cores); i < 8; ++i)
            core[i] = i < n ? cores[i] - '0' : -1;
        policy = setting("POLICY", 1), others_rest = true;
        on = true, on.notify_all();
    }
    void sleep() { on = false, others_rest = false; }
    void run(u32 n, const std::function<void(u32)> &f) {
        work = &f, left = n, ticket.store(uint64_t(n) << 32, std::memory_order_release);
        while (take())
            ;
        for (u32 n; (n = left.load(std::memory_order_acquire));)
            rest_while(left, n);
    }
};

// The threads that launch the NPU have a core to themselves. On any other, they would starve the team's thread there, which
// has the lowest priority, and everybody would wait for its job. Neuron moves the calling thread to cores 4 to 6 in every
// run, so go back each time.
static std::atomic<int> launch_core{6};
static void stay_on_launch_core() { stay_on(launch_core); }
// Runs a session from a thread of its own, so that the CPU can prepare the next run meanwhile.
class Runner {
    std::atomic<u32> state{0};
    std::thread thread;

  public:
    double took = 0;
    std::vector<std::pair<double, double>> ran;
    std::unique_ptr<Session> s;
    Shared *program = nullptr;          // To run in place of a session, see `experts`.
    std::vector<std::vector<u32 *>> at; // The bodies of the loads of each matrix.
    int serial = 0;
    explicit Runner(std::unique_ptr<Session> session) : s(std::move(session)) {
        thread = std::thread([this] {
            for (;;) {
                for (const double until = now() + 500; !state && now() < until;)
                    rest_while(state, 0u);
                state.wait(0), stay_on_launch_core();
                const double from = now();
                const double t = program ? program->run() : s->compute();
                stay_on_launch_core();
                took += t, ran.push_back({from, from + t});
                state = 0, state.notify_all();
            }
        });
    }
    void start() { state = 1, state.notify_all(); }
    void wait() {
        while (state)
            rest_while(state, 1u);
    }
    void run() {
        const double from = now(), t = s->compute();
        took += t, ran.push_back({from, from + t});
    }
    void aim(u32 matrix, const Loads::Part &p) {
        for (u32 *body : at[matrix]) {
            std::memcpy(body + Loads::STREAM, p.stream, sizeof p.stream), std::memcpy(body + Loads::TABLE, p.table, sizeof p.table);
            body[Loads::DECODER] = (body[Loads::DECODER] & 0xFFFF) | p.escape;
            flush(body, Loads::LOAD % 128 * 4);
        }
    }
    void renew() { TRY(NeuronExecution_setBoostHint(s->go, ++serial & 1 ? 99 : 100)); }

    // A session may only read memory that was once bound to it. So bind the buffers of other sessions to input `slot`, one
    // after another, and keep the address at which this session sees each. They stay in its reach when the input gets its
    // own buffer back. Give the loads their addresses only after that, because binding writes all of them anew.
    std::vector<std::pair<u32 *, size_t>> lists;
    u32 slot = 0;
    u32 meet(NeuronMemory *other) {
        std::vector<std::vector<u32>> old;
        for (auto [w, n] : lists)
            old.push_back({w, w + n});
        bind(other, 0);
        u32 found = ~0u;
        for (size_t i = 0; i < lists.size(); ++i)
            for (size_t k = 0; k < lists[i].second; ++k)
                if (lists[i].first[k] != old[i][k])
                    found = std::min(found, lists[i].first[k]);
        if (found == ~0u)
            std::printf("FAIL no address for a buffer\n"), _exit(1);
        return found;
    }
    // Attention's caches and DeltaNet's states lie in a buffer for each layer. `follow` binds what is named `cache` to one after another,
    // and remembers which words of the list hold addresses in it. `point` moves those words to the buffer at `base`.
    std::vector<std::pair<u32 *, u32>> moving;
    std::vector<u32> follow(const std::vector<NeuronMemory *> &caches) {
        std::vector<u32> bases;
        std::vector<std::vector<u32>> old;
        for (NeuronMemory *cache : caches) {
            u32 ins = 0, outs = 0;
            for (const Session::Entry &e : s->entries) {
                const u32 i = e.in ? ins++ : outs++;
                if (e.file == "cache")
                    TRY(e.in ? NeuronExecution_setInputFromMemory(s->go, i, nullptr, cache, e.at, e.bound) : NeuronExecution_setOutputFromMemory(s->go, i, nullptr, cache, e.at, e.bound));
            }
            s->compute();
            if (old.empty())
                for (auto [w, n] : lists)
                    old.push_back({w, w + n});
            else if (moving.empty())
                for (size_t i = 0; i < lists.size(); ++i)
                    for (size_t k = 0; k < lists[i].second; ++k)
                        if (lists[i].first[k] != old[i][k])
                            moving.push_back({lists[i].first + k, 0});
            u32 base = ~0u;
            for (auto [w, rest] : moving)
                base = std::min(base, *w);
            bases.push_back(base);
        }
        if (moving.empty())
            std::printf("FAIL no addresses of the cache\n"), _exit(1);
        bases[0] = ~0u; // Before the first move nobody knew which words to look at.
        for (size_t i = 0, at = 0; i < lists.size(); ++i)
            for (size_t k = 0; k < lists[i].second && at < moving.size(); ++k)
                if (moving[at].first == lists[i].first + k)
                    bases[0] = std::min(bases[0], old[i][k]), ++at;
        for (auto &[w, rest] : moving)
            rest = *w - bases.back();
        return bases;
    }
    void point(u32 base) {
        for (auto [w, rest] : moving)
            *w = base + rest, flush(w, 4);
    }
    // The same for a session's own buffers of these names, which hold what several runs in a row need, STRIDE bytes apart.
    // `slide` moves the session to the k-th.
    static constexpr size_t STRIDE = (1 << 20) + (64 << 10); // As in prompt.py.
    std::vector<std::pair<u32 *, u32>> sliding;
    void slides(const std::set<std::string> &names) {
        const auto shift = [&](size_t by) {
            u32 ins = 0, outs = 0;
            for (const Session::Entry &e : s->entries) {
                const u32 i = e.in ? ins++ : outs++;
                if (NeuronMemory *mine = names.count(e.file) ? s->buffers.at(e.file)->memory : nullptr)
                    TRY(e.in ? NeuronExecution_setInputFromMemory(s->go, i, nullptr, mine, e.at + by, e.bound) : NeuronExecution_setOutputFromMemory(s->go, i, nullptr, mine, e.at + by, e.bound));
            }
            s->compute();
        };
        shift(0);
        std::vector<std::vector<u32>> old;
        for (auto [w, n] : lists)
            old.push_back({w, w + n});
        shift(STRIDE);
        for (size_t i = 0; i < lists.size(); ++i)
            for (size_t k = 0; k < lists[i].second; ++k)
                if (lists[i].first[k] == old[i][k] + STRIDE / 32)
                    sliding.push_back({lists[i].first + k, old[i][k]});
                else if (lists[i].first[k] != old[i][k])
                    std::printf("FAIL an address moved by something else\n"), _exit(1);
        if (sliding.empty())
            std::printf("FAIL no addresses to slide\n"), _exit(1);
        shift(0);
    }
    void slide(u32 k) {
        for (auto [w, first] : sliding)
            *w = first + k * STRIDE / 32, flush(w, 4);
    }
    void home() { bind(s->buffers.at(s->entries[slot].file)->memory, s->entries[slot].at); }

  private:
    void bind(NeuronMemory *other, size_t from) {
        TRY(NeuronExecution_setInputFromMemory(s->go, slot, nullptr, other, from, s->entries[slot].bound));
        s->compute();
    }
};

// 1 / (1 + e^-x) to about 0.0005.
static inline float16x8_t gate_of(float16x8_t x) {
    const float16x8_t v = vminq_f16(vmaxq_f16(vnegq_f16(x), vdupq_n_f16(-9.5f)), vdupq_n_f16(10.25f));
    const float16x8_t n = vrndnq_f16(vmulq_n_f16(v, 1.442695f));
    // The logarithm of 2 in two parts, or its rounding error would count.
    const float16x8_t f = vfmsq_n_f16(vfmsq_n_f16(v, n, 0.6875f), n, 0.00564718f);
    float16x8_t p = vfmaq_f16(vdupq_n_f16(1 / 6.f), f, vdupq_n_f16(1 / 24.f));
    p = vfmaq_f16(vdupq_n_f16(0.5f), f, p), p = vfmaq_f16(vdupq_n_f16(1), f, p), p = vfmaq_f16(vdupq_n_f16(1), f, p);
    const float16x8_t e = vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(p), vshlq_n_s16(vcvtq_s16_f16(n), 10)));
    return vdivq_f16(vdupq_n_f16(1), vaddq_f16(vdupq_n_f16(1), e));
}
static float dot(const half *a, const half *b, u32 n) {
    float32x4_t s[4] = {};
    for (u32 i = 0; i < n; i += 16) {
        const float16x8_t a0 = vld1q_f16(a + i), b0 = vld1q_f16(b + i), a1 = vld1q_f16(a + i + 8), b1 = vld1q_f16(b + i + 8);
        s[0] = vfmlalq_low_f16(s[0], a0, b0), s[1] = vfmlalq_high_f16(s[1], a0, b0);
        s[2] = vfmlalq_low_f16(s[2], a1, b1), s[3] = vfmlalq_high_f16(s[3], a1, b1);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}
// to = from * factor, where the factor may be far outside of FP16.
static void scaled(const half *from, float factor, half *to, u32 n) {
    for (u32 i = 0; i < n; i += 8) {
        const float16x8_t v = vld1q_f16(from + i);
        vst1q_f16(to + i, vcvt_high_f16_f32(vcvt_f16_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(v)), factor)), vmulq_n_f32(vcvt_high_f32_f16(v), factor)));
    }
}
// to = (raw + bias) * scale, as every matrix of the wide networks still needs.
static void finished(const half *raw, const half *bias, const half *scale, half *to, u32 n) {
    for (u32 i = 0; i < n; i += 8)
        vst1q_f16(to + i, vmulq_f16(vaddq_f16(vld1q_f16(raw + i), vld1q_f16(bias + i)), vld1q_f16(scale + i)));
}

// A thread that does one thing at a time for the main one.
class Helper {
    std::atomic<u32> state{0};
    std::function<void()> work;
    std::thread thread;

  public:
    Helper() {
        thread = std::thread([this] {
            for (;;) {
                for (const double until = now() + 500; !state && now() < until;)
                    rest_while(state, 0u);
                state.wait(0), stay_on_launch_core(), work(), state = 0;
            }
        });
    }
    void start(std::function<void()> f) { work = std::move(f), state = 1, state.notify_all(); }
    void wait() {
        while (state)
            rest_while(state, 1u);
    }
};

struct Prompt {
    Model &m;
    Team team{6};
    Helper launcher; // Starts the NPU while the main thread leads the CPU's work.
    std::map<std::string, std::unique_ptr<Runner>> nets;
    std::map<std::pair<u32, std::string>, const half *> constants;
    std::vector<std::array<Loads::Part, MATRICES>> weights = std::vector<std::array<Loads::Part, MATRICES>>(LAYERS); // Streams from the start of their buffer.
    // Where each wide network sees the buffer of each step, for those with experts the buffer that has them, and the state or
    // cache.
    std::map<std::string, std::vector<u32>> sees, sees_cache;
    // For all tokens of the prompt: residual, input and result of the experts, the drafter's taps, and n-grams.
    std::vector<half> r, y, taps, given;
    std::vector<float> block, share0, share; // The shares are those of the block before the experts, and of the experts.
    struct Pick {
        u32 token;
        uint8_t expert;
        float share;
    };
    std::vector<Pick> picks;
    std::vector<half> flat; // DeltaNet's projections of one lot, behind those of the three tokens before it.
    enum Stage { NORM, IDLE, GATE, FLAT_, STATE, RESIDUAL, CHOOSE, PLAN, FILL, PREPARE, SERVE, FLASH, SCATTER, GRAMS_, LEARN, STAGES };
    static constexpr const char *NAMES[] = {"norms", "waiting for the NPU", "gates", "convolution", "states", "residual", "choosing", "planning", "filling slots", "next layer's weights", "waiting for experts", "flash", "adding up",
                                            "n-grams", "drafter"};
    double spent[STAGES] = {}, since = 0;
    u32 launches = 0, late = 0, distinct = 0;
    void did(Stage s) {
        const double t = now();
        spent[s] += t - since;
        if (std::getenv("LINE"))
            line.push_back({since, t, NAMES[s]});
        since = t;
    }
    struct Event {
        double from, to;
        std::string what;
    };
    std::vector<Event> line;

    const half *constant(u32 layer, const char *name) const {
        const auto found = constants.find({layer, name});
        if (found == constants.end())
            std::printf("FAIL no constant %s for layer %u\n", name, layer), _exit(1);
        return found->second;
    }
    using Known = std::map<std::string, std::vector<std::array<u32, 9>>>; // For each network, a matrix and its 8 sizes.
    static Known known() {
        Known all;
        FILE *f = std::fopen("wide.loads", "r");
        char name[32];
        std::array<u32, 9> a;
        while (f && std::fscanf(f, "%31s %u %u %u %u %u %u %u %u %u", name, &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7], &a[8]) == 10)
            all[name].push_back(a);
        if (!f)
            std::printf("FAIL no wide.loads\n"), _exit(1);
        std::fclose(f);
        return all;
    }
    static std::vector<std::vector<u32 *>> sorted(const std::vector<std::array<u32, 9>> &want, const std::vector<u32 *> &loads, const std::string &name) {
        std::vector<std::vector<u32 *>> found(MATRICES);
        for (const auto &w : want) {
            found.resize(std::max<size_t>(found.size(), w[0] + 1));
            for (u32 *body : loads) {
                bool same = true;
                for (u32 k = 0; k < 8; ++k)
                    same &= body[Loads::STREAM + k + 1] - body[Loads::STREAM + k] == w[k + 1];
                if (same)
                    found[w[0]].push_back(body);
            }
            if (found[w[0]].empty())
                std::printf("FAIL network %s has no load for matrix %u\n", name.c_str(), w[0]), _exit(1);
        }
        return found;
    }
    // Where a step's buffer holds its large matrices. The shared expert there is that of the layer before.
    void remember(u32 step) {
        for (u32 k = 0; k < MATRICES; ++k) {
            const u32 *body = m.dense[step].matrix[k];
            if (!body[8])
                continue;
            Loads::Part &p = weights[k >= SHARED_GATE ? step - 1 : step][k];
            for (u32 i = 0; i < 9; ++i)
                p.stream[i] = body[i] + m.arenas[step].dense / 32;
            std::memcpy(p.table, body + 9, sizeof p.table), p.escape = body[15];
        }
    }

    explicit Prompt(Model &model) : m(model) {}
    // The same part of a matrix, as a session sees it that has its buffer at `base`.
    static Loads::Part moved(u32 base, Loads::Part p) {
        for (u32 &x : p.stream)
            x += base;
        return p;
    }
    void open() {
        const Known all = known();
        const double start = now();
        if (std::getenv("MEMORY"))
            show_buffers("before the wide networks");
        static_assert(sizeof m.dense[0].matrix == MATRICES * 64);
        for (u32 n = 0; n <= LAYERS; ++n)
            remember(n);
        Model::Buffers made;
        for (const auto &[name, copies] : WIDE_NETWORKS)
            for (u32 c = 0; c < copies; ++c) {
                const std::string own = name + std::to_string(c);
                Model::Buffers mine;
                size_t in = 0, out = 0, from, bytes;
                char kind[8], buffer[64];
                const bool attends = name == "near" || name == "attention", looks = name == "look", caches = attends || looks || name == "state";
                if (!is_wanted(name))
                    continue;
                const std::string plan = own + ".plan";
                FILE *f = std::fopen(plan.c_str(), "r");
                while (f && std::fscanf(f, "%7s %63s %zu %zu", kind, buffer, &from, &bytes) == 4)
                    if (!std::strncmp(buffer, own.c_str(), own.size()))
                        (kind[0] == 'i' ? in : out) = std::max(kind[0] == 'i' ? in : out, from + bytes);
                if (!f)
                    std::printf("FAIL no %s\n", plan.c_str()), _exit(1);
                std::fclose(f);
                for (const auto &[end, size] : {std::pair{".in", in}, std::pair{".out", out}}) {
                    Buffer *b = mine[own + end] = made[own + end] = new Buffer((size + (looks ? std::max(blocks - 1, 1u) * Runner::STRIDE : 0) + 4096 + 4095) / 4096 * 4096);
                    char *p = m.held[own + end] = b->lock();
                    std::memset(p, 0, b->size), clean(p, b->size);
                }
                const Arena &some = m.arenas[attends || looks ? 3 : 0];
                if (caches)
                    mine["cache"] = looks ? some.cache : some.buffer;
                if (looks) // It reads the queries where the network before left them.
                    mine["ask0.out"] = made.at("ask0.out");
                auto s = Session::of(name + ".net");
                s->bind(plan.c_str(), mine, {{"cache", looks ? 0 : some.own}}), s->compute();
                auto runner = std::make_unique<Runner>(std::move(s));
                const std::set<int> &lists = runner->s->lists;
                if (all.count(name)) // The state's network has no weights.
                    runner->at = sorted(all.at(name), loads_in(lists), name);
                for (int g : lists) {
                    const size_t size = lseek(g, 0, SEEK_END);
                    if (void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, g, 0); p != MAP_FAILED)
                        runner->lists.push_back({static_cast<u32 *>(p), size / 4});
                }
                runner->slot = name == "out" ? 0 : 1;
                auto &seen = sees[own] = std::vector<u32>(LAYERS + 1);
                if (name != "grams" && name != "taps" && name != "known") {
                    for (u32 n = 0; n <= LAYERS; ++n) {
                        const bool front = n < LAYERS && (name == "mix" || name == "out" || (full(n) ? attends || name == "ask" : name == "delta"));
                        if (front || (n && name == "feed"))
                            seen[n] = runner->meet(m.arenas[n].buffer->memory);
                    }
                    if (caches) {
                        std::vector<NeuronMemory *> theirs; // They begin at the same place in the buffers of all steps.
                        for (u32 l = 0; l < LAYERS; ++l)
                            if (full(l) == (name != "state"))
                                theirs.push_back((looks ? m.arenas[l].cache : m.arenas[l].buffer)->memory);
                        const auto found = runner->follow(theirs);
                        for (u32 l = 0, i = 0; l < LAYERS; ++l)
                            sees_cache[own].push_back(full(l) == (name != "state") ? found[i++] : 0);
                    }
                    if (looks)
                        runner->slides({"look0.in", "look0.out"});
                    runner->home();
                }
                nets[own] = std::move(runner);
                if (std::getenv("MEMORY"))
                    show_buffers(("after " + own).c_str());
            }
        for (const char *lane : LANES)
            nets[lane] = std::make_unique<Runner>(nullptr);
        size_t size = 0;
        const int f = ::open("wide.small", O_RDONLY | O_CLOEXEC);
        size = f < 0 ? 0 : lseek(f, 0, SEEK_END);
        const auto *all_small = static_cast<const half *>(mmap(nullptr, size, PROT_READ, MAP_SHARED | MAP_POPULATE, f, 0));
        FILE *index = std::fopen("wide.index", "r");
        u32 layer;
        char name[64];
        size_t at, count;
        while (index && std::fscanf(index, "%u %63s %zu %zu", &layer, name, &at, &count) == 4)
            constants[{layer, name}] = all_small + at;
        if (!size || !index)
            std::printf("FAIL no constants for the prompt\n"), _exit(1);
        std::fclose(index), close(f);
        std::printf("wide networks ready after %.1f s\n", (now() - start) / 1e6);
        // Touch the memory for prompts of usual length now, because the first use of a page takes time.
        for (std::vector<half> *v : {&r, &y, &taps, &given})
            v->resize(USUAL * (v == &r ? STREAMS : v == &taps ? DEEP : 1) * H);
        block.resize(USUAL * H);
        // Android has dropped the experts' scales meanwhile to make room for the banks. Read them again now, and not one page at
        // a time during the first prompt.
        for (u32 l = 0; l < LAYERS; ++l)
            for (u32 e = 0; e < EXPERTS; ++e)
                for (u32 i = 0; i < 3072; i += 2048)
                    *const_cast<volatile const half *>(m.scale_of(l, e) + i);
        flat.resize((LOT + 3) * FLAT);
        for (Side &s : sides)
            s.values.resize(LOT * 4096), s.gates.resize(LOT * 4096);
    }
    template <class T = half> T *at(const std::string &name, size_t offset = 0) { return m.at<T>(name, offset); }

    // Point a mix network at the two matrices of layer `l`, and give it the factors of the first one's results.
    void aim_mix(const char *name, half *small, u32 l, const char *block, u32 first) {
        Runner &net = *nets[name];
        const u32 base = sees[name][l];
        net.aim(0, moved(base, weights[l][first])), net.aim(1, moved(base, weights[l][first + 1])), net.renew();
        given_scales(constant(l, (std::string(block) + ".down.scale").c_str()), constant(l, (std::string(block) + ".down.bias").c_str()), small, 256, 512);
    }
    static void given_scales(const half *scale, const half *bias, half *to, u32 n, u32 next) {
        for (u32 i = 0; i < n; ++i)
            to[i] = scale[i], to[next + i] = scale[i] * bias[i];
        flush(to, n * 2), clean(to + next, n * 2);
    }
    // A token's four streams at unit length times their gains, and each stream's share of the block's result.
    static void normed(const half *from, const half *gain, const half *inject, half *x, float *part) {
        for (u32 s = 0; s < STREAMS; ++s) {
            const half *v = from + s * H, *g = gain + s * H;
            const float f = 1 / std::sqrt(dot(v, v, H) + 1e-6f * H);
            for (u32 i = 0; i < H; i += 8) {
                const float16x8_t a = vld1q_f16(v + i), b = vld1q_f16(g + i);
                const float32x4_t low = vmulq_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(a)), f), vcvt_f32_f16(vget_low_f16(b)));
                const float32x4_t high = vmulq_f32(vmulq_n_f32(vcvt_high_f32_f16(a), f), vcvt_high_f32_f16(b));
                vst1q_f16(x + s * H + i, vcvt_high_f16_f32(vcvt_f16_f32(low), high));
            }
        }
        for (u32 s = 0; s < STREAMS; ++s)
            part[s] = 1 / (1 + std::exp(-dot(x, inject + s * STREAMS * H, STREAMS * H)));
        flush(x, STREAMS * H * 2);
    }
    // The mixed stream: every channel's sum over the four streams, each behind its gate.
    static void gated(const half *x, const half *raw, const half *bias, const half *scale, half *to) {
        flush(raw, STREAMS * H * 2), settle();
        for (u32 i = 0; i < H; i += 8) {
            float16x8_t sum = vdupq_n_f16(0);
            for (u32 s = 0; s < STREAMS * H; s += H)
                sum = vfmaq_f16(sum, vld1q_f16(x + s + i), gate_of(vmulq_f16(vaddq_f16(vld1q_f16(raw + s + i), vld1q_f16(bias + s + i)), vld1q_f16(scale + s + i))));
            vst1q_f16(to + i, sum);
        }
    }
    static void add_block(half *to, const float *part, const float *result) {
        for (u32 s = 0; s < STREAMS; ++s)
            for (u32 i = 0; i < H; i += 8) {
                half *p = to + s * H + i;
                const float16x8_t v = vld1q_f16(p);
                const float32x4_t low = vfmaq_n_f32(vcvt_f32_f16(vget_low_f16(v)), vld1q_f32(result + i), part[s]);
                const float32x4_t high = vfmaq_n_f32(vcvt_high_f32_f16(v), vld1q_f32(result + i + 4), part[s]);
                vst1q_f16(p, vcvt_high_f16_f32(vcvt_f16_f32(low), high));
            }
    }

    // What the solver needs of a lot. There are two, so that the next lot's projections need not wait for it.
    struct Side {
        std::vector<half> values, gates;               // [token, 4096]
        float left[VALUES][LOT], beta[VALUES][LOT]; // What each token leaves of the state, and how much it writes.
    } sides[2];
    void forget(u32 l) { // The NPU has changed the state, so what the CPU may still hold of it is wrong.
        half *own = at("own" + std::to_string(l));
        team.run(VALUES, [&](u32 h) { clean(own + h * DIM * DIM, DIM * DIM * 2); });
    }
    // The network takes one number for each head, and the hardware wants each of them at a multiple of 16 bytes. Side by side
    // most heads would read a zero, and forget all lots before the last one.
    static constexpr u32 APART = 8;
    static constexpr u32 KEYS = VALUES / 2, WROTE = 2048, HEAD = LOT * DIM, LAST_KEYS = WROTE + VALUES * HEAD, LINED = LAST_KEYS + KEYS * HEAD;
    void keep_keys() { // What the network does next is to write these tokens into the state.
        half *in = at("state0.in");
        team.run(KEYS, [&](u32 h) { std::memcpy(in + LAST_KEYS + h * HEAD, in + LINED + 2 * h * HEAD, HEAD * 2), clean(in + LAST_KEYS + h * HEAD, HEAD * 2); });
    }
    // DeltaNet's input for the state's network: the convolution, and queries and keys of length 1.
    void convolve(u32 l, u32 a, u32 n) {
        if (a)
            keep_keys();
        Side &side = sides[a / LOT % 2];
        const half *raw = at("delta0.out"), *raw_z = raw + LOT * FLAT, *raw_ab = raw_z + LOT * 4096;
        const half *z_bias = constant(l, "delta.z.bias"), *z_scale = constant(l, "delta.z.scale");
        const half *bias = constant(l, "delta.qkv.bias"), *scale = constant(l, "delta.qkv.scale"), *kernel = constant(l, "delta.kernel");
        const half *offset = constant(l, "delta.offset"), *rate = constant(l, "delta.rate");
        half *history = at("own" + std::to_string(l), MIB), *lined = at("state0.in") + LINED;
        std::memcpy(flat.data(), history, 3 * FLAT * 2);
        team.run(n, [&](u32 t) {
            const half *line = raw + t * FLAT, *ab = raw_ab + t * 2 * VALUES, *z = raw_z + t * 4096;
            flush(line, FLAT * 2), flush(ab, 2 * VALUES * 2), flush(z, 4096 * 2), settle();
            finished(line, bias, scale, &flat[(t + 3) * FLAT], FLAT);
            for (u32 i = 0; i < 4096; i += 8)
                vst1q_f16(&side.gates[t * 4096 + i], gate_of(vmulq_f16(vaddq_f16(vld1q_f16(z + i), vld1q_f16(z_bias + i)), vld1q_f16(z_scale + i))));
            for (u32 h = 0; h < VALUES; ++h) {
                const float z = 2 * (float(ab[h]) + float(offset[h]));
                side.left[h][t] = std::exp(-float(rate[h]) * (std::max(z, 0.f) + std::log1p(std::exp(-std::fabs(z)))));
                side.beta[h][t] = 1 / (1 + std::exp(-float(ab[VALUES + h])));
            }
        });
        team.run(n, [&](u32 t) {
            const half *f = &flat[t * FLAT];
            alignas(64) half x[2 * KEYS * DIM];
            for (u32 i = 0; i < FLAT; i += 8) {
                float16x8_t v = vmulq_f16(vld1q_f16(kernel + i), vld1q_f16(f + i));
                for (u32 k = 1; k < 4; ++k)
                    v = vfmaq_f16(v, vld1q_f16(kernel + k * FLAT + i), vld1q_f16(f + k * FLAT + i));
                vst1q_f16(i < 4096 ? x + i : &side.values[t * 4096 + i - 4096], vmulq_f16(v, gate_of(v)));
            }
            for (u32 h = 0; h < 2 * KEYS; ++h) { // The channels start with the queries, and the network wants the keys first.
                half *to = lined + (h < KEYS ? (2 * h + 1) * HEAD : 2 * (h - KEYS) * HEAD) + t * DIM;
                scaled(x + h * DIM, 1 / std::sqrt(dot(x + h * DIM, x + h * DIM, DIM) + 1e-6f), to, DIM), flush(to, DIM * 2);
            }
            settle();
        });
        std::memcpy(history, &flat[n * FLAT], 3 * FLAT * 2), clean(history, 3 * FLAT * 2);
        did(FLAT_);
    }
    // What the tokens change for each other, from what they read in the state and from the products of their keys. Then what
    // goes into DeltaNet's last matrix, and what the state's network will write.
    void solve_all(u32 a, u32 n) {
        const Side &side = sides[a / LOT % 2];
        const half *seen = at("state0.out"), *like = seen + 2 * VALUES * HEAD;
        half *in = at("state0.in"), *to = at("out0.in");
        const bool unit = has_tiles();
        std::atomic<u32> next{0};
        team.run(unit ? on_unit : VALUES, [&](u32) {
            for (u32 h; (h = next++) < VALUES;) {
                alignas(64) thread_local float read[LOT][DIM];
                const Lot lot{seen + 2 * h * HEAD, like + h / 2 * 2 * LOT * LOT, &side.values[h * DIM], 4096, side.left[h], side.beta[h], n, read, in + WROTE + h * HEAD};
                flush(lot.seen, 2 * HEAD * 2), flush(lot.like, 2 * LOT * LOT * 2), settle();
                if (unit) {
                    thread_local Between between;
                    between.load(lot), solve_on_tiles(lot, between);
                } else
                    solve(lot);
                flush(lot.write, HEAD * 2);
                float all = 1;
                for (u32 t = 0; t < n; ++t) {
                    const float *y = read[t];
                    float32x4_t sum[4] = {vdupq_n_f32(1e-6f * DIM * DIM / 16), sum[0], sum[0], sum[0]};
                    for (u32 i = 0; i < DIM; i += 16)
                        for (u32 k = 0; k < 4; ++k)
                            sum[k] = vfmaq_f32(sum[k], vld1q_f32(y + i + 4 * k), vld1q_f32(y + i + 4 * k));
                    const float f = 1 / std::sqrt(vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3]))));
                    half *x = to + t * 4096 + h * DIM;
                    for (u32 i = 0; i < DIM; i += 8) {
                        const float16x8_t g = vld1q_f16(&side.gates[t * 4096 + h * DIM + i]);
                        const float16x8_t v = vcvt_high_f16_f32(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(y + i), f)), vmulq_n_f32(vld1q_f32(y + i + 4), f));
                        vst1q_f16(x + i, vmulq_f16(v, g));
                    }
                    flush(x, DIM * 2), all *= side.left[h][t];
                }
                in[h * APART] = all, settle();
            }
        });
        clean(in, VALUES * APART * 2), did(STATE);
    }

    // Where the results of `ask` and `look` lie, in values.
    static constexpr u32 QUERY = LOT * EACH * WIDE, KEY = PAIR * QUERY, GATES = KEY + 2 * PAIR * LOT * WIDE, SHORT_ONES = GATES + LOT * PAIR * EACH * WIDE;
    static u32 blocks_until(u32 tokens) { return (tokens + BLOCK - 1) / BLOCK; }
    // Long texts: keep the new keys and values, and choose what each token looks at. A mask for each block of the cache says so.
    void look_around(u32 l, u32 first, u32 n) {
        const half *out = at("ask0.out"), *asked = out + SHORT_ONES;
        char *cache = at<char>("cache" + std::to_string(l)), *mask = at<char>("look0.in");
        team.run(2 * PAIR * 8, [&](u32 job) { // A lot lies in one block or in two.
            const u32 k = job / 8, from = job % 8 * LOT / 8, until = std::min(n, from + LOT / 8);
            for (u32 t = from; t < until; ++t) {
                const half *line = out + KEY + (k * LOT + t) * WIDE;
                flush(line, LINE), settle();
                char *to = cache + cached(k, first + t);
                std::memcpy(to, line, LINE), flush(to, LINE);
            }
            settle();
        });
        clean(asked, n * INDEX_ROWS * 2);
        Sights &s = m.sights[l / 4];
        s.extend(asked, n);
        const u32 many = blocks_until(first + n);
        team.run((n + 3) / 4, [&](u32 job) {
            constexpr u32 G = Sights::GROUP;
            thread_local std::vector<uint8_t> chosen;
            chosen.resize(PAST / G + 1);
            for (u32 t = job * 4; t < std::min(n, job * 4 + 4); ++t) {
                const u32 place = first + t, groups = s.choose(asked + t * INDEX_ROWS, place, chosen.data());
                for (u32 b = 0; b < many; ++b) {
                    half *line = reinterpret_cast<half *>(mask + b * Runner::STRIDE) + t * BLOCK;
                    std::fill(line, line + BLOCK, Places::NEVER);
                    for (u32 g = b * BLOCK / G; g < std::min(groups, (b + 1) * BLOCK / G); ++g)
                        if (chosen[g])
                            std::memset(line + g % (BLOCK / G) * G, 0, G * 2);
                    for (u32 p = std::max(groups * G, b * BLOCK); p <= place && p < (b + 1) * BLOCK; ++p) // Behind the last whole group.
                        line[p % BLOCK] = 0;
                    flush(line, BLOCK * 2);
                }
            }
            settle();
        });
        s.commit(asked, n), did(CHOOSE);
    }
    // Put together what each head of each token read in the blocks. A block counts as much as its scores do in a softmax over all
    // of them: e to its best score, over the share that this one had there.
    void gather(u32 first, u32 n) {
        const half *open = at("ask0.out") + GATES;
        half *in = at("out0.in");
        const u32 many = blocks_until(first + n);
        const char *out = at<char>("look0.out");
        for (u32 b = 0; b < many; ++b)
            clean(out + b * Runner::STRIDE + MIB, 4 * 4096);
        team.run((n + 3) / 4, [&](u32 job) {
            for (u32 t = job * 4; t < std::min(n, job * 4 + 4); ++t) {
                half *to = in + t * HEADS_WIDE;
                const half *gate = open + t * HEADS_WIDE;
                flush(gate, HEADS_WIDE * 2);
                for (u32 h = 0; h < PAIR * EACH; ++h) {
                    const u32 row = h % EACH * LOT + t;
                    float best[MOST_BLOCKS], part[MOST_BLOCKS], most = -INFINITY, sum = 0;
                    for (u32 b = 0; b < many; ++b) {
                        const auto *small = reinterpret_cast<const half *>(out + b * Runner::STRIDE + MIB + h / EACH * 8192);
                        best[b] = small[row], part[b] = small[2048 + row], most = std::max(most, best[b]);
                    }
                    for (u32 b = 0; b < many; ++b)
                        sum += part[b] = best[b] < most - 30 ? 0 : std::exp(best[b] - most) / std::max(float(part[b]), 1e-4f);
                    float16x8_t all[WIDE / 8] = {};
                    for (u32 b = 0; b < many; ++b)
                        if (const float f = part[b] / sum; f > 0) {
                            const half *line = reinterpret_cast<const half *>(out + b * Runner::STRIDE) + (h / EACH * EACH * LOT + row) * WIDE;
                            flush(line, LINE), settle();
                            for (u32 i = 0; i < WIDE / 8; ++i)
                                all[i] = vfmaq_n_f16(all[i], vld1q_f16(line + i * 8), half(f));
                        }
                    settle();
                    for (u32 i = 0; i < WIDE / 8; ++i)
                        vst1q_f16(to + h * WIDE + i * 8, vmulq_f16(all[i], vld1q_f16(gate + h * WIDE + i * 8)));
                }
                flush(to, HEADS_WIDE * 2);
            }
            settle();
        });
        did(STATE);
    }
    static constexpr u32 HEADS_WIDE = PAIR * EACH * WIDE;

    // What attention needs besides its tokens, for `n` of them from position `first`.
    void attention_before(half *in, u32 seen, u32 first, u32 n) {
        half *cosine = in + LOT * H + 9216 * 2 + 4608, *sine = cosine + LOT * WIDE, *empty = sine + LOT * WIDE;
        team.run((n + 15) / 16, [&](u32 job) {
            for (u32 t = job * 16; t < std::min(n, job * 16 + 16); ++t) {
                half *c = cosine + t * WIDE, *s = sine + t * WIDE;
                for (u32 i = 0; i < WIDE; ++i)
                    c[i] = 1, s[i] = 0;
                for (u32 i = 0; i < 32; ++i) {
                    const double angle = (first + t) * std::pow(1e7, -double(i) / 32);
                    c[i] = c[i + 32] = std::cos(angle), s[i] = s[i + 32] = std::sin(angle);
                }
                flush(c, WIDE * 2), flush(s, WIDE * 2);
            }
            settle();
        });
        for (u32 t = 0; t < seen; ++t)
            empty[t] = t < first ? 0 : -1000;
        if (seen)
            clean(empty, seen * 2);
    }
    // Keep the new keys and values in the cache of layer `l`.
    void attention_after(u32 l, const half *out, u32 first, u32 n) {
        const half *fresh = out + LOT * H;
        half *cache = at("cache" + std::to_string(l));
        team.run(2 * PAIR, [&](u32 k) {
            half *to = cache + cached(k, first) / 2;
            const half *from = fresh + k * LOT * WIDE;
            flush(from, n * WIDE * 2), settle(), std::memcpy(to, from, n * WIDE * 2), clean(to, n * WIDE * 2);
        });
    }

    // Everything in layer `l` before its experts. A lot of tokens goes through these steps, which alternate between the CPU
    // and the NPU. While one works on a lot, the other works on the next lot. Lots share the networks' buffers, so a step
    // must wait until the lot before is past the step `past`, which is the last one that uses the same buffers.
    struct Step {
        Runner *net;
        std::function<void(u32 a, u32 n)> run; // For `n` tokens from number `a`.
        u32 past;
    };
    void flow(const std::vector<Step> &steps) {
        const u32 lots = (picks_of + LOT - 1) / LOT;
        std::vector<std::atomic<u32>> at_step(lots);
        std::atomic<u32> news{0}; // Changes with every step that is done.
        const auto serve = [&](bool npu) {
            for (bool more = true; more;) {
                more = false;
                u32 seen = news.load(std::memory_order_acquire);
                for (u32 u = 0; u < lots; ++u) { // The oldest lot that can go on.
                    const u32 k = at_step[u].load(std::memory_order_acquire);
                    if (k == steps.size())
                        continue;
                    more = true;
                    if (!steps[k].net == npu || (u && at_step[u - 1].load(std::memory_order_acquire) <= steps[k].past))
                        continue;
                    const u32 a = u * LOT, n = std::min(LOT, picks_of - a);
                    if (npu) {
                        if (steps[k].run) // Whether this lot needs the step at all.
                            steps[k].run(a, n);
                        else
                            steps[k].net->run();
                        stay_on_launch_core();
                    } else {
                        did(IDLE), steps[k].run(a, n);
                    }
                    at_step[u].store(k + 1, std::memory_order_release), ++news;
                    seen = ~0u; // Look again at once.
                    break;
                }
                rest_while(news, seen);
            }
        };
        if (lots == 1) { // Nothing to overlap.
            for (const Step &k : steps)
                if (!k.net)
                    k.run(0, picks_of);
                else
                    k.run ? k.run(0, picks_of) : k.net->run(), stay_on(7), did(IDLE);
            return;
        }
        launcher.start([&] { serve(true); }), serve(false), launcher.wait(), did(IDLE);
    }
    // Point the networks at the weights of layer `l`, and give them its factors.
    void prepare(u32 l, u32 first) {
        const auto small = [&](const char *name) { return constant(l, name); };
        aim_mix("mix0", at("mix0.in") + LOT * STREAMS * H, l, "attn", ATTN_DOWN), aim_mix("mix1", at("mix1.in") + LOT * STREAMS * H, l, "mlp", MLP_DOWN);
        Runner &feed = *nets["feed0"];
        if (full(l)) {
            const char *before = nullptr;
            for (u32 a = 0; a < picks_of; a += LOT) { // Those that some lot will use.
                const char *name = looks(first + a);
                if (name == before)
                    continue;
                before = name;
                Runner &net = *nets[name];
                net.aim(0, moved(sees[name][l], weights[l][IN]));
                half *to = at(std::string(name) + ".in") + LOT * H;
                if (is_long()) {
                    Runner &out = *nets["out0"];
                    out.aim(0, moved(sees["out0"][l], weights[l][OUT])), out.renew();
                    half *index = to + 2 * 9216 + 4608 + 2 * LOT * WIDE;
                    std::memcpy(index, m.arenas[l].held + m.arenas[l].index, INDEX_BYTES), clean(index, INDEX_BYTES);
                } else
                    net.aim(1, moved(sees[name][l], weights[l][OUT])), net.point(sees_cache[name][l]);
                net.renew();
                given_scales(small("attention.in.scale"), small("attention.in.bias"), to, 9216, 9216);
                std::memcpy(to + 2 * 9216, small("attention.gain"), 4608 * 2), clean(to + 2 * 9216, 4608 * 2);
            }
        } else {
            Runner &in = *nets["delta0"], &out = *nets["out0"];
            in.aim(0, moved(sees["delta0"][l], weights[l][IN])), in.aim(1, moved(sees["delta0"][l], weights[l][Z])), in.renew();
            out.aim(0, moved(sees["out0"][l], weights[l][OUT])), out.renew();
            half *ab = at("delta0.in") + LOT * H;
            Runner &state = *nets["state0"];
            state.point(sees_cache["state0"][l]), state.renew();
            half *wrote = at("state0.in"); // Nothing yet.
            std::fill(wrote, wrote + VALUES * APART, half(1)), clean(wrote, VALUES * APART * 2);
            std::memset(wrote + WROTE, 0, VALUES * HEAD * 2), clean(wrote + WROTE, VALUES * HEAD * 2);
            std::memcpy(ab, small("delta.a"), VALUES * H * 2), std::memcpy(ab + VALUES * H, small("delta.b"), VALUES * H * 2), clean(ab, 2 * VALUES * H * 2);
        }
        for (u32 k = 0; k < 3; ++k)
            feed.aim(k, moved(sees["feed0"][l + 1], weights[l][SHARED_GATE + k]));
        feed.renew();
        half *fed = at("feed0.in") + LOT * H;
        given_scales(small("shared.gate.scale"), small("shared.gate.bias"), fed, 512, 512), given_scales(small("shared.up.scale"), small("shared.up.bias"), fed + 1024, 512, 512);
        // The network scores with the routers of this layer and of the next. One half of its matrix holds the even layers'.
        for (u32 k = l ? l + 1 : 0; k < std::min(l + 2, LAYERS); ++k) {
            half *to = fed + 2048 + k % 2 * EXPERTS * H;
            std::memcpy(to, constant(k, "router"), EXPERTS * H * 2), clean(to, EXPERTS * H * 2);
        }
    }
    void front(u32 l, u32 first) {
        Runner &mix = *nets["mix0"], &mix2 = *nets["mix1"], &feed = *nets["feed0"], &state = *nets["state0"];
        const bool last = l + 1 == LAYERS; // Its experts only matter for the last token, which the usual network handles.
        const auto small = [&](const char *name) { return constant(l, name); };
        const auto net_of = [&, first](u32 a) { return std::string(full(l) ? looks(first + a) : "delta0"); };
        const auto rest = [&](u32 a, u32 n) { return !last || (ends && a + n == picks_of); };
        half *x = at("mix0.in"), *x2 = at("mix1.in"), *fed = at("feed0.in");

        const auto norm = [&](u32 a, u32 n) {
            if (!a && begun)
                return;
            const half *gain = small("attn.gain"), *inject = small("attn.inject");
            team.run(n, [&](u32 t) { normed(&r[(a + t) * STREAMS * H], gain, inject, x + t * STREAMS * H, &share0[(a + t) * STREAMS]), settle(); });
            did(NORM);
        };
        const auto gate = [&](u32 a, u32 n) {
            const half *raw = at("mix0.out"), *bias = small("attn.up.bias"), *scale = small("attn.up.scale");
            half *middle = at(net_of(a) + ".in");
            const u32 tap = std::find(TAPPED, TAPPED + DEEP, l) - TAPPED;
            team.run(n, [&](u32 t) {
                gated(x + t * STREAMS * H, raw + t * STREAMS * H, bias, scale, middle + t * H), clean(middle + t * H, H * 2);
                if (tap < DEEP)
                    std::memcpy(&taps[((a + t) * DEEP + tap) * H], middle + t * H, H * 2);
            });
            if (full(l))
                attention_before(middle, is_long() ? 0 : sight(first + a), first + a, n);
            did(GATE);
        };
        const auto add = [&](u32 a, u32 n) {
            if (full(l) && !is_long())
                attention_after(l, at(net_of(a) + ".out"), first + a, n);
            const half *done = at(full(l) && !is_long() ? net_of(a) + ".out" : "out0.out"), *b = small(full(l) ? "attention.out.bias" : "delta.out.bias"), *s = small(full(l) ? "attention.out.scale" : "delta.out.scale");
            const half *gain = small("mlp.gain"), *inject = small("mlp.inject");
            team.run(n, [&](u32 t) {
                alignas(64) float result[H];
                const half *line = done + t * H;
                flush(line, H * 2), settle();
                for (u32 i = 0; i < H; ++i)
                    result[i] = (float(line[i]) + float(b[i])) * float(s[i]);
                half *mine = &r[(a + t) * STREAMS * H];
                add_block(mine, &share0[(a + t) * STREAMS], result);
                if (!last || (ends && a + t + 1 == picks_of))
                    normed(mine, gain, inject, x2 + t * STREAMS * H, &share[(a + t) * STREAMS]), settle();
            });
            did(RESIDUAL);
        };
        const auto gate2 = [&](u32 a, u32 n) {
            if (!rest(a, n))
                return;
            const half *raw = at("mix1.out"), *bias = small("mlp.up.bias"), *scale = small("mlp.up.scale");
            team.run(n, [&](u32 t) {
                gated(x2 + t * STREAMS * H, raw + t * STREAMS * H, bias, scale, fed + t * H), clean(fed + t * H, H * 2);
                std::memcpy(&y[(a + t) * H], fed + t * H, H * 2);
            });
            did(GATE);
        };
        const auto choose = [&](u32 a, u32 n) {
            if (!rest(a, n))
                return;
            const half *score = at("feed0.out"), *down = score + LOT * 2 * EXPERTS, *open = small("shared.open");
            const half *b = small("shared.down.bias"), *s = small("shared.down.scale");
            team.run(n, [&](u32 t) {
                const half *line = down + t * H, *mine = score + (2 * t + l % 2) * EXPERTS, *next = score + (2 * t + 1 - l % 2) * EXPERTS;
                flush(line, H * 2), flush(score + 2 * t * EXPERTS, 2 * EXPERTS * 2), settle();
                const float gate = 1 / (1 + std::exp(-dot(open, &y[(a + t) * H], H)));
                float *to = &block[(a + t) * H], top[FULL_TOP], sum = 0;
                for (u32 i = 0; i < H; ++i)
                    to[i] = (float(line[i]) + float(b[i])) * float(s[i]) * gate;
                u32 best[FULL_TOP];
                Model::best_of(mine, TOP, best, top);
                for (u32 k = 0; k < TOP; ++k)
                    sum += std::exp(top[k] - top[0]);
                for (u32 k = 0; k < TOP; ++k)
                    picks[(a + t) * TOP + k] = {a + t, uint8_t(best[k]), std::exp(top[k] - top[0]) / sum};
                if (l + 2 < LAYERS) {
                    u32 likely[POSSIBLE];
                    float high[POSSIBLE];
                    Model::best_of(next, POSSIBLE, likely, high);
                    for (u32 i = 0; i < POSSIBLE; ++i)
                        for (char now = expected[likely[i]]; char(i) < now && !expected[likely[i]].compare_exchange_weak(now, i);)
                            ;
                }
            });
            did(CHOOSE);
        };
        const auto wanted = [&](Runner &net) {
            return [&, rest](u32 a, u32 n) {
                if (rest(a, n))
                    net.run();
            };
        };
        if (full(l) && is_long())
            flow({{nullptr, norm, 2}, {&mix, {}, 2}, {nullptr, gate, 3}, {nets["ask0"].get(), {}, 6}, {nullptr, [&](u32 a, u32 n) { look_around(l, first + a, n); }, 5},
                  {nets["look0"].get(), [&](u32 a, u32 n) { look(l, blocks_until(first + a + n)); }, 6}, {nullptr, [&](u32 a, u32 n) { gather(first + a, n); }, 7},
                  {nets["out0"].get(), {}, 8}, {nullptr, add, 10}, {&mix2, wanted(mix2), 10}, {nullptr, gate2, 11}, {&feed, wanted(feed), 12}, {nullptr, choose, 12}});
        else if (full(l))
            flow({{nullptr, norm, 2}, {&mix, {}, 2}, {nullptr, gate, 3}, {&mix, [&](u32 a, u32) { nets[net_of(a)]->run(); }, 4}, {nullptr, add, 6}, {&mix2, wanted(mix2), 6},
                  {nullptr, gate2, 7}, {&feed, wanted(feed), 8}, {nullptr, choose, 8}});
        else
            flow({{nullptr, norm, 2}, {&mix, {}, 2}, {nullptr, gate, 3}, {nets["delta0"].get(), {}, 4}, {nullptr, [&](u32 a, u32 n) { convolve(l, a, n); }, 5}, {&state, {}, 6},
                  {nullptr, [&](u32 a, u32 n) { solve_all(a, n); }, 7}, {nets["out0"].get(), {}, 8}, {nullptr, add, 10}, {&mix2, {}, 10}, {nullptr, gate2, 11}, {&feed, {}, 12},
                  {nullptr, choose, 12}});
        // The last lot's own writes still have to go into the state. The network does that while the experts begin.
        if (!full(l))
            keep_keys(), did(FLAT_), launcher.start([&state] { state.run(); }), storing = int(l);
    }
    int storing = -1; // The layer whose state is on its way.
    void stored() {
        if (storing >= 0)
            launcher.wait(), forget(u32(storing)), storing = -1;
    }
    // The next layer's router, applied to this layer's input, already names most of the experts that will be missing there.
    // Reading them now gives the flash a layer's time. `expected` is an expert's best rank among the 16 best of any token.
    // The likely ones are read, the likeliest first, in place of the unlikely ones that are held.
    static constexpr char LIKELY = 7, POSSIBLE = 16;
    static constexpr size_t WORTHWHILE = 12;
    std::atomic<char> expected[EXPERTS]{};
    void foresee(u32 l) {
        Model::Layer &layer = m.layers[l];
        std::vector<u32> wanted, spare;
        for (u32 e = 0; e < EXPERTS && l + 1 < LAYERS; ++e)
            if (layer.where[e] < 0 && expected[e] < LIKELY)
                wanted.push_back(e);
        // A few are as quickly read when they are missed, and then none of them is a mistake.
        if (wanted.size() < WORTHWHILE)
            wanted.clear();
        for (u32 p = layer.fixed; p < layer.places; ++p)
            if (!layer.coming[p] && (layer.who[p] < 0 || expected[layer.who[p]] > LIKELY))
                spare.push_back(p);
        const auto key = [&](u32 p) { return layer.who[p] < 0 ? std::pair(-100, 0.f) : std::pair(-int(expected[layer.who[p]]), layer.worth[layer.who[p]]); };
        std::sort(spare.begin(), spare.end(), [&](u32 a, u32 b) { return key(a) < key(b); });
        std::stable_sort(wanted.begin(), wanted.end(), [&](u32 a, u32 b) { return expected[a] < expected[b]; });
        for (u32 i = 0; i < std::min(wanted.size(), spare.size()); ++i, ++foreseen)
            m.place(l, wanted[i], spare[i]), layer.coming[spare[i]] = 1, m.flash.add(l, wanted[i], spare[i], 1, false);
        for (auto &e : expected)
            e = POSSIBLE;
    }
    u32 foreseen = 0;
    // The attention network that sees far enough back.
    static u32 sight(u32 position) { return position <= 248 ? 248 : 1016; }
    static const char *looks(u32 position) { return is_long() ? "ask0" : position <= 248 ? "near0" : "attention0"; }
    // Read the first `many` blocks of layer `l`'s cache, one after another.
    void look(u32 l, u32 many) {
        Runner &net = *nets["look0"];
        for (u32 b = 0; b < many; ++b)
            net.point(sees_cache["look0"][l] + b * u32(BLOCK_BYTES / 32)), net.slide(b), settle(), net.renew(), net.run();
    }
    u32 picks_of = 0;   // Tokens in this prompt.
    bool ends = true;   // Whether they are the last ones, so that a word follows.
    bool begun = false; // Whether the first lot has its first step behind it.
    u32 on_unit = 3; // Threads that share the CPU's matrix unit.

    // The two networks for experts. Most experts serve a few tokens and some serve many, so one has 32 slots of 8 rows and 16
    // of 16, and the other 16 slots of 64. `cost` is about how long a run takes, in ms.
    struct Kind {
        std::vector<u32> rows;
        double cost;
    };
    static constexpr u32 SMALL_ONES = 32, MIDDLE_ONES = 16, LARGE_ONES = 16;
    const Kind light{[] { std::vector<u32> v(SMALL_ONES + MIDDLE_ONES, 8); std::fill(v.begin() + SMALL_ONES, v.end(), 16); return v; }(), 1.05};
    const Kind heavy{std::vector<u32>(LARGE_ONES, 64), 0.72};
    struct Piece { // Tokens `from` to `from + count - 1` of those that want an expert.
        u32 expert, from, count;
    };
    struct Batch { // One run of either.
        const Kind *kind;
        std::vector<Piece> slots;                       // `count` is 0 for a slot that is not used.
        std::vector<std::pair<const Pick *, u32>> rows; // By token, with the row of the network that serves each.
    };
    using Wants = std::vector<std::vector<const Pick *>>;

    // Which runs serve these experts with the least time. Those at the end of `some` come late from flash, so they go last.
    std::vector<Batch> packed(const Wants &wants, const std::vector<u32> &some) const {
        std::vector<Batch> best;
        double least = INFINITY;
        for (const bool use_heavy : {true, false}) {
            std::vector<Piece> large, middle, small;
            for (u32 e : some) {
                u32 at = 0, left = wants[e].size();
                const auto take = [&](std::vector<Piece> &to, u32 most) {
                    const u32 n = std::min(left, most);
                    to.push_back({e, at, n}), at += n, left -= n;
                };
                while (use_heavy && left > 16)
                    take(large, 64);
                while (left > 8)
                    take(middle, 16);
                if (left)
                    take(small, 8);
            }
            const u32 heavies = (large.size() + LARGE_ONES - 1) / LARGE_ONES;
            for (std::vector<Piece> *from : {&middle, &small}) // Slots of a heavy run that would stay empty.
                while (large.size() < heavies * LARGE_ONES && !from->empty())
                    large.insert(large.begin(), from->front()), from->erase(from->begin());
            u32 lights = 0;
            for (;; ++lights) { // A middle piece without a slot takes two small ones.
                const u32 placed = std::min<u32>(middle.size(), lights * MIDDLE_ONES), over = middle.size() - placed;
                if (lights * (SMALL_ONES + MIDDLE_ONES) - placed >= small.size() + 2 * over)
                    break;
            }
            for (; middle.size() > lights * MIDDLE_ONES; middle.erase(middle.begin())) {
                const Piece p = middle.front();
                small.insert(small.begin(), {{p.expert, p.from, 8}, {p.expert, p.from + 8, p.count - 8}});
            }
            const double cost = heavies * heavy.cost + lights * light.cost;
            if (cost >= least)
                continue;
            least = cost, best.clear();
            std::vector<Batch> a(lights, Batch{&light, std::vector<Piece>(light.rows.size()), {}}), b(heavies, Batch{&heavy, std::vector<Piece>(heavy.rows.size()), {}});
            for (u32 i = 0; i < large.size(); ++i)
                b[i / LARGE_ONES].slots[i % LARGE_ONES] = large[i];
            // From the last run backwards, so that late experts end up there and the empty slots in the first.
            u32 next = lights * MIDDLE_ONES;
            const auto slot = [&](u32 i) -> Piece & { return a[i / MIDDLE_ONES].slots[SMALL_ONES + i % MIDDLE_ONES]; };
            for (; !middle.empty(); middle.pop_back())
                slot(--next) = middle.back();
            u32 tiny = lights * SMALL_ONES;
            for (; !small.empty(); small.pop_back())
                (tiny ? (--tiny, a[tiny / SMALL_ONES].slots[tiny % SMALL_ONES]) : slot(--next)) = small.back();
            for (u32 i = 0; i < std::max(lights, heavies); ++i) { // In turn, the last of both at the end.
                if (i + heavies >= std::max(lights, heavies))
                    best.push_back(b[i + heavies - std::max(lights, heavies)]);
                if (i + lights >= std::max(lights, heavies))
                    best.push_back(a[i + lights - std::max(lights, heavies)]);
            }
        }
        return best;
    }
    // Two runs can be with the NPU at once, each in one of the two hosts.
    static constexpr const char *LANES[] = {"experts0", "experts1"};
    // Give the slots of a run their experts and rows.
    void fill(u32 l, u32 lane, const Wants &wants, Batch &b) {
        Shared &net = *m.for_rows[full(l + 1)][lane][b.kind == &heavy];
        net.aim(l + 1, 0), nets[LANES[lane]]->program = &net;
        u32 total = 0;
        for (u32 n : b.kind->rows)
            total += n;
        half *in = at(lane ? "rows1.in" : "rows0.in"), *small = in + total * H;
        const Model::Layer &layer = m.layers[l];
        const bool blank = setting("BLANK", 0);
        for (u32 k = 0, first = 0; k < b.slots.size(); first += b.kind->rows[k++]) {
            const Piece &p = b.slots[k];
            const u32 place = p.count ? layer.where[p.expert] : layer.places; // Zeros for a slot that is not used.
            net.seat(k, &layer.parts[3 * place], 0, layer.bank_of(place));
            for (u32 i = first + p.count; blank && i < first + b.kind->rows[k]; ++i)
                std::memset(in + i * H, 0, H * 2), flush(in + i * H, H * 2);
            if (!p.count)
                continue;
            std::memcpy(small + k * 2 * 512, m.scale_of(l, p.expert), 2048);
            for (u32 i = 0; i < p.count; ++i)
                b.rows.push_back({wants[p.expert][p.from + i], first + i});
        }
        clean(small, b.slots.size() * 2 * 1024);
        std::sort(b.rows.begin(), b.rows.end(), [](const auto &p, const auto &q) { return p.first < q.first; });
        constexpr u32 SOME = 16;
        team.run((b.rows.size() + SOME - 1) / SOME, [&](u32 job) {
            for (u32 i = job * SOME; i < std::min<size_t>(b.rows.size(), (job + 1) * SOME); ++i) {
                half *to = in + b.rows[i].second * H;
                std::memcpy(to, &y[b.rows[i].first->token * H], H * 2), flush(to, H * 2);
            }
            settle();
        });
        ++launches;
    }
    // Add what the experts of a finished run gave to their tokens.
    void scatter(u32 l, u32 lane, const Batch &b) {
        const half *out = at(lane ? "rows1.out" : "rows0.out");
        // Cut the rows into jobs between tokens, so that no two threads add to the same one.
        std::vector<u32> cuts{0};
        for (u32 i = 1; i < b.rows.size(); ++i)
            if (b.rows[i].first->token != b.rows[i - 1].first->token && i - cuts.back() >= 12)
                cuts.push_back(i);
        cuts.push_back(b.rows.size());
        team.run(cuts.size() - 1, [&](u32 job) {
            for (u32 i = cuts[job]; i < cuts[job + 1]; ++i) {
                const auto &[pick, row] = b.rows[i];
                const half *line = out + row * H, *scale = m.scale_of(l, pick->expert) + 1024;
                float *to = &block[pick->token * H];
                flush(line, H * 2), settle();
                for (u32 k = 0; k < H; k += 8) {
                    const float16x8_t v = vld1q_f16(line + k), s = vld1q_f16(scale + k);
                    vst1q_f32(to + k, vfmaq_f32(vld1q_f32(to + k), vmulq_n_f32(vcvt_f32_f16(vget_low_f16(v)), pick->share), vcvt_f32_f16(vget_low_f16(s))));
                    vst1q_f32(to + k + 4, vfmaq_f32(vld1q_f32(to + k + 4), vmulq_n_f32(vcvt_high_f32_f16(v), pick->share), vcvt_high_f32_f16(s)));
                }
            }
        });
    }
    // The routed experts of layer `l` for all tokens, and the end of the layer.
    void experts(u32 l) {
        Model::Layer &layer = m.layers[l];
        Wants wants(EXPERTS);
        for (const Pick &p : picks)
            wants[p.expert].push_back(&p);
        // An expert is worth as much as if the usual passes had read the prompt, four tokens each of which the later ones count
        // less. With more, the prompt's experts would stay too long and the reply would miss its own.
        const float a_token = std::pow(m.fade, 1.f / PACE), all = std::pow(a_token, float(picks_of));
        const float each = (1 + m.later + m.later * m.later + m.later * m.later * m.later) / PACE;
        std::vector<u32> todo;
        for (u32 e = 0; e < EXPERTS; ++e) {
            layer.worth[e] *= all;
            for (const Pick *p : wants[e])
                layer.worth[e] += each * std::pow(a_token, float(picks_of - 1 - p->token));
            if (!wants[e].empty())
                todo.push_back(e);
        }
        distinct += todo.size();
        // Now it is known which of the reads for this layer are of no use.
        for (const auto &j : m.flash.cancel(l, [&](u32 e) { return wants[e].empty(); }))
            layer.where[j.expert] = layer.who[j.place] = -1, layer.coming[j.place] = 0, --foreseen;
        foresee(l + 1), did(PLAN);
        struct Flight {
            u32 lane;
            Batch batch;
        };
        std::deque<Flight> flying; // Runs that the NPU has, the oldest first.
        const auto land = [&] {
            const auto &[lane, batch] = flying.front();
            nets[LANES[lane]]->wait(), did(SERVE), scatter(l, lane, batch), did(SCATTER), flying.pop_front();
        };
        while (!todo.empty()) {
            // Those that are here come first. As many others as there is room for follow, which takes the places of experts
            // that nothing wants any more. The rest waits for the next round.
            std::vector<u32> some, missing, rest;
            for (u32 e : todo)
                (layer.where[e] >= 0 ? some : missing).push_back(e);
            u32 held = 0;
            for (u32 e : some)
                held += u32(layer.where[e]) >= layer.fixed;
            std::vector<char> safe(EXPERTS);
            for (const auto *list : {&some, &missing})
                for (u32 e : *list)
                    safe[e] = true;
            u32 room = layer.places - layer.fixed - held;
            for (u32 p = layer.fixed; p < layer.places; ++p) // Nobody wants these after all, but they are still being read.
                room -= layer.coming[p] && layer.who[p] >= 0 && !safe[layer.who[p]];
            if (missing.size() > room)
                rest.assign(missing.begin() + room, missing.end()), missing.resize(room);
            for (u32 e : missing) {
                const u32 p = m.room(l, e, [&](int other) { return other >= 0 && safe[other]; });
                const u32 pieces = missing.size() > 6 ? 1 : m.pieces; // Pieces come sooner, but whole experts make better use of the flash.
                layer.coming[p] = pieces, m.flash.add(l, e, p, pieces), ++late;
            }
            std::stable_partition(some.begin(), some.end(), [&](u32 e) { return !layer.coming[layer.where[e]]; });
            some.insert(some.end(), missing.begin(), missing.end());
            did(PLAN);
            for (Batch &b : packed(wants, some)) {
                if (flying.size() == 2)
                    land();
                const u32 lane = flying.empty() ? 0 : 1 - flying.back().lane;
                fill(l, lane, wants, b), did(FILL);
                for (const Piece &p : b.slots)
                    if (p.count)
                        for (const auto &c = layer.coming[layer.where[p.expert]]; const int left = c;)
                            if (!m.flash.help())
                                rest_while(c, left);
                did(FLASH);
                nets[LANES[lane]]->start(), flying.push_back({lane, std::move(b)});
            }
            if (rest.empty()) // The NPU is busy for a while.
                stored(), prepare(l + 1, m.position), did(PREPARE);
            while (!flying.empty())
                land();
            todo = rest;
        }
    // The end of the layer, and for the first lot the start of the next one while its residual is at hand.
        const half *gain = constant(l + 1, "attn.gain"), *inject = constant(l + 1, "attn.inject");
        half *x = at("mix0.in");
        begun = l > 0; // Layer 1 first gets the n-grams.
        team.run(picks_of, [&](u32 t) {
            half *mine = &r[t * STREAMS * H];
            add_block(mine, &share[t * STREAMS], &block[t * H]);
            if (begun && t < LOT)
                normed(mine, gain, inject, x + t * STREAMS * H, &share0[t * STREAMS]), settle();
        });
        did(RESIDUAL);
    }

    // The n-gram embedding, which layer 1 adds to the residual first.
    void words(u32 count) {
        m.readers.wait();
        const half *key_b = constant(1, "ple.key.bias"), *key_s = constant(1, "ple.key.scale"), *value_b = constant(1, "ple.value.bias"), *value_s = constant(1, "ple.value.scale");
        const half *gain = constant(1, "ple.gain");
        half *in = at("grams0.in");
        const half *out = at("grams0.out");
        std::vector<half> lined((9 + count) * STREAMS * H);
        std::memcpy(lined.data(), at("past"), 9 * STREAMS * H * 2);
        for (u32 a = 0; a < count; a += LOT) {
            const u32 n = std::min(LOT, count - a);
            std::memcpy(in, &given[a * H], n * H * 2), clean(in, n * H * 2);
            nets["grams0"]->run();
            team.run(n, [&](u32 t) {
                const half *raw = out + t * STREAMS * H, *raw_v = out + LOT * STREAMS * H + t * H;
                flush(raw, STREAMS * H * 2), flush(raw_v, H * 2), settle();
                half key[STREAMS * H], value[H], *mine = &r[(a + t) * STREAMS * H], *late_ = &lined[(9 + a + t) * STREAMS * H];
                finished(raw, key_b, key_s, key, STREAMS * H), finished(raw_v, value_b, value_s, value, H);
                const float length = dot(value, value, H);
                for (u32 s = 0; s < STREAMS; ++s) {
                    const half *k = key + s * H, *v = mine + s * H, *g = gain + s * H;
                    float like = 0;
                    for (u32 i = 0; i < H; ++i)
                        like += float(k[i]) * float(v[i]) * float(g[i]);
                    like /= std::sqrt(dot(k, k, H) + 1e-6f * H) * std::sqrt(dot(v, v, H) + 1e-6f * H);
                    const float gate = 1 / (1 + std::exp(-like / std::sqrt(std::fabs(like) + 1e-6f)));
                    const float f = gate / std::sqrt(gate * gate * length + 1e-6f * H);
                    for (u32 i = 0; i < H; ++i)
                        late_[s * H + i] = value[i] * f, mine[s * H + i] += half(value[i] * gate);
                }
            });
        }
        const half *kernel[4] = {constant(1, "ple.kernel0"), constant(1, "ple.kernel1"), constant(1, "ple.kernel2"), constant(1, "ple.kernel3")};
        team.run(count, [&](u32 t) {
            half *mine = &r[t * STREAMS * H];
            for (u32 i = 0; i < STREAMS * H; i += 8) {
                float16x8_t v = vdupq_n_f16(0);
                for (u32 k = 0; k < 4; ++k)
                    v = vfmaq_f16(v, vld1q_f16(kernel[k] + i), vld1q_f16(&lined[(t + 3 * k) * STREAMS * H + i]));
                vst1q_f16(mine + i, vaddq_f16(vld1q_f16(mine + i), vmulq_f16(v, gate_of(v))));
            }
        });
        std::memcpy(at("past"), &lined[count * STREAMS * H], 9 * STREAMS * H * 2), clean(at("past"), 9 * STREAMS * H * 2);
        did(GRAMS_);
    }

    // Fill the drafter's memory. The prompt's last token goes through its usual network with the first guess.
    void learn(u32 first, u32 count) {
        constexpr u32 LINES = DEEP * PAIR;
        const half *b1 = constant(LAYERS, "fc.bias"), *s1 = constant(LAYERS, "fc.scale"), *b2 = constant(LAYERS, "known.bias"), *s2 = constant(LAYERS, "known.scale");
        const half *gain = constant(LAYERS, "known.gain");
        half *in = at("taps0.in"), *next = at("known0.in");
        const half *out = at("taps0.out"), *last = at("known0.out");
        const u32 many = count - ends;
        for (u32 a = 0; a < many; a += LOT) {
            const u32 n = std::min(LOT, many - a);
            if (first + a + n + MEMORY <= m.text.size()) // It would forget these before it guesses anything.
                continue;
            team.run(n, [&](u32 t) { std::memcpy(in + t * DEEP * H, &taps[(a + t) * DEEP * H], DEEP * H * 2), clean(in + t * DEEP * H, DEEP * H * 2); });
            nets["taps0"]->run();
            team.run(n, [&](u32 t) {
                half *x = next + t * H;
                flush(out + t * H, H * 2), settle(), finished(out + t * H, b1, s1, x, H);
                scaled(x, 1 / std::sqrt(dot(x, x, H) + 1e-6f * H), x, H), clean(x, H * 2);
            });
            nets["known0"]->run();
            team.run(n, [&](u32 t) {
                half x[2 * LINES * DIM];
                flush(last + t * 2 * LINES * DIM, sizeof x), settle(), finished(last + t * 2 * LINES * DIM, b2, s2, x, 2 * LINES * DIM);
                const u32 place = first + a + t;
                float cosine[DIM / 2], sine[DIM / 2];
                for (u32 i = 0; i < DIM / 2; ++i) {
                    const double angle = place * std::pow(1e7, -double(i) / (DIM / 2));
                    cosine[i] = std::cos(angle), sine[i] = std::sin(angle);
                }
                for (u32 j = 0; j < LINES; ++j) {
                    half *k = x + j * DIM;
                    scaled(k, 1 / std::sqrt(dot(k, k, DIM) + 1e-12f), k, DIM);
                    for (u32 i = 0; i < DIM / 2; ++i) {
                        const float p = float(k[i]) * float(gain[j * DIM + i]), q = float(k[i + DIM / 2]) * float(gain[j * DIM + i + DIM / 2]);
                        k[i] = p * cosine[i] - q * sine[i], k[i + DIM / 2] = q * cosine[i] + p * sine[i];
                    }
                    for (u32 w = 0; w < 2; ++w) {
                        half *to = at("memory") + ((2 * (j / PAIR) + w) * PAIR + j % PAIR) * MEMORY * DIM + place % MEMORY * DIM;
                        std::memcpy(to, x + (w * LINES + j) * DIM, DIM * 2), flush(to, DIM * 2);
                    }
                }
                settle();
            });
        }
        half *masked = at("masked");
        const u32 wide = MEMORY + 2 * ROWS;
        for (u32 k = 0; k < PAIR * EACH * ROWS; ++k)
            for (u32 t = first + many > MEMORY ? std::max(first, first + many - MEMORY) : first; t < first + many; ++t)
                masked[k * wide + t % MEMORY] = 0;
        clean(masked, PAIR * EACH * ROWS * wide * 2);
        m.learnt = first + many;
        for (u32 k = 0; k < DEEP && ends; ++k)
            std::memcpy(at("tap" + std::to_string(k)), &taps[((count - 1) * DEEP + k) * H], H * 2), clean(at("tap" + std::to_string(k)), H * 2);
        did(LEARN);
    }

    // Read the tokens of the text from `position` to its end. Returns the word that follows. A long text goes in chapters,
    // because everything about its tokens is kept in memory until the last layer is done.
    static constexpr u32 USUAL = 256;
    static constexpr float PACE = 4; // Tokens a pass, for what experts are worth.
    std::function<void(u32)> told; // Hears how many tokens are done, in tokens for which all layers are.
    int run() {
        int next = 0;
        while (m.position < m.text.size()) {
            const u32 most = setting("CHAPTER", 2048), left = m.text.size() - m.position, parts = (left + most - 1) / most;
            next = chapter(std::min(left, (left / parts + LOT - 1) / LOT * LOT));
        }
        return next;
    }
    int chapter(u32 count) {
        const u32 first = m.position;
        ends = first + count == m.text.size();
        resting = setting("REST", 1);
        launch_core = int(setting("LAUNCH", 6));
        on_unit = u32(setting("UNIT", 4));
        picks_of = count, launches = late = distinct = foreseen = 0, std::fill(spent, spent + STAGES, 0);
        for (auto &[name, net] : nets)
            net->took = 0, net->ran.clear();
        line.clear();
        const double start = since = now();
        r.resize(size_t(count) * STREAMS * H), y.resize(size_t(count) * H), block.resize(size_t(count) * H), share0.resize(count * STREAMS), share.resize(count * STREAMS);
        given.resize(size_t(count) * H), taps.resize(size_t(count) * DEEP * H), picks.resize(count * TOP);
        m.aside.wait(), m.readers.wait(), m.looked = 0;
        m.readers.start(16 * count, [&, first](u32 i) { m.grams.part(m.text, first + i / 16, i % 16, &given[size_t(i) * DIM]); });
        team.wake(std::getenv("TEAM") ? std::getenv("TEAM") : "54321");
        cpu_set_t was;
        sched_getaffinity(0, sizeof was, &was), stay_on(7);
        team.run(count, [&](u32 t) {
            half *x = &r[t * STREAMS * H];
            m.word(m.text[first + t], x);
            for (u32 s = 1; s < STREAMS; ++s)
                std::memcpy(x + s * H, x, H * 2);
        });
        begun = false, foresee(LAYERS - 1), prepare(0, first), did(FILL);
        for (u32 l = 0; l < LAYERS; ++l) {
            if (l == 1)
                words(count);
            front(l, first);
            for (u32 t = 0; t < count && m.trace; ++t) // A part of them, because the whole trace takes minutes to fetch.
                if (t % 16 == 15 || t + 1 == count)
                    std::fwrite(&r[t * STREAMS * H], 2, STREAMS * H, m.trace);
            if (l + 1 < LAYERS)
                experts(l), m.give_way(64, l + 1); // Experts for the next layer are on their way already.
            if (told && l % 4 == 3)
                told(first + count * (l + 1) / LAYERS);
        }
        // The usual networks go on from here: the experts of the last layer and the scores of all words, for the last token.
        if (ends) {
            const u32 t = count - 1;
            half *residual = at("r1"), *x = at("x1"), *part = at("share1"), *score = at("score");
            for (u32 row = 0; row < MOST; ++row) { // All rows the same, because an infinity that lies in another one spoils the first, see `Model::prepare`.
                std::memcpy(residual + row * STREAMS * H, &r[t * STREAMS * H], STREAMS * H * 2), std::memcpy(x + row * H, &y[t * H], H * 2);
                for (u32 s = 0; s < STREAMS; ++s)
                    part[row * STREAMS + s] = share[t * STREAMS + s];
            }
            clean(residual, MOST * STREAMS * H * 2), clean(x, MOST * H * 2);
            std::memcpy(score, at("feed0.out") + (2 * (t % LOT) + (LAYERS - 1) % 2) * EXPERTS, EXPERTS * 2), clean(score, EXPERTS * 2), clean(part, MOST * STREAMS * 2);
        }
        for (std::atomic<bool> &u : m.updated)
            u = true;
        if (!is_long())
            std::memset(at("empty") + first, 0, count * 2), clean(at("empty") + first, count * 2);
        u32 one = 1;
        const int next = ends ? m.word(0, m.last(one)[0]) : 0;
        since = now();
        learn(first, count);
        team.sleep(), sched_setaffinity(0, sizeof was, &was), m.position += count;
        report(count, now() - start);
        if (ends && count > USUAL) // A long prompt's memory is of no use to the reply.
            for (std::vector<half> *v : {&r, &y, &taps, &given})
                v->resize(v->size() / count * USUAL), v->shrink_to_fit();
        return next;
    }
    void report(u32 count, double took) {
        std::printf("read %u tokens in %.1f ms, %.1f tokens/s. %.1f distinct experts a layer, %.1f read ahead, %.1f missing, %u runs of experts\n ", count, took / 1e3, count / took * 1e6,
                    distinct / 39., foreseen / 39., late / 39., launches);
        for (u32 s = 0; s < STAGES; ++s)
            std::printf(" %s %.1f,", NAMES[s], spent[s] / 1e3);
        std::vector<std::pair<double, double>> all;
        for (const auto &[name, net] : nets)
            all.insert(all.end(), net->ran.begin(), net->ran.end());
        std::sort(all.begin(), all.end());
        double busy = 0, end = 0;
        for (auto [from, to] : all)
            busy += std::max(0., to - std::max(from, end)), end = std::max(end, to);
        std::printf(" the NPU had work for %.1f ms\n", busy / 1e3);
        if (std::getenv("NETS"))
            for (const auto &[name, net] : nets)
                if (!net->ran.empty())
                    std::printf("%s: %zu runs of %.0f us\n", name.c_str(), net->ran.size(), net->took / net->ran.size());
        if (const char *layer = std::getenv("LINE")) {
            std::vector<double> starts;
            for (const Event &e : line)
                if (e.what == NAMES[CHOOSE] && (starts.empty() || e.from > starts.back() + 3000))
                    starts.push_back(e.from);
            for (const auto &[name, net] : nets)
                for (auto [from, to] : net->ran)
                    line.push_back({from, to, "                          " + name});
            std::sort(line.begin(), line.end(), [](const Event &a, const Event &b) { return a.from < b.from; });
            const double begin = starts.at(std::atoi(layer));
            for (const Event &e : line)
                if (e.from >= begin && e.from < begin + 36000)
                    std::printf("%7.0f %6.0f %s\n", e.from - begin, e.to - e.from, e.what.c_str());
        }
    }
};
