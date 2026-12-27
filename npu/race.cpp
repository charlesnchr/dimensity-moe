// Time networks against each other. Their inputs are zeros, because the time does not depend on them.
// usage: race ROUNDS RUNS NET...
//
// Every round gives each network RUNS runs in a row, in turn, so that all meet the same clocks and the same heat. The first
// network of a round is about 0.1 ms slower than it would be elsewhere. Settings in the environment:
//
// NET@LOADS or NET@LOADS:LINES lets that many of the experts' matrices read zeros, as an empty slot does. With LINES their
// loads stop after so many lines of 1,024 weights, of 1,024.
//
// warm      runs after a change of network that do not count, 2 unless set
// before    ms of runs that do not count at the start, 2000 unless set. A phone that was asleep needs them to reach its clocks
// new       change a setting before every run, which renews the command list as new experts would: 1 the boost hint, 2 the
//           deadline, 3 the abort time, 4 the processor's boost. With `half`, only in every other round, to see what it costs
// cores     cores to keep awake with threads of the lowest priority, as digits: 765. `awake` is how many of them, from core
//           7 or `pin` down, and `nice` gives them that priority
// busy      cores to keep busy at `level`, a nice value, 19 unless set. Unlike the lowest priority that keeps their clock up
// pin       the core of the main thread
// fast      share of the full speed to ask for, out of 1,024, for the main thread, and `faster` for those that stay awake.
//           The adb shell may not do so
// scenario  the driver's hint, 1 for performance unless set, and -1 for none. `ddr` and `cpu` are its boosts, up to 99
// deadline  marks the runs as real-time work, in ms
// gap       us to wait between runs
// hog       lets a thread on core 7 read this many MB of memory every ms, to see whether traffic raises the memory's clock. With
//           `half`, only in every other round, and the thread stays busy without reading in the others
// clocks    prints the clocks of cores 0, 4 and 7 every so many ms
#include "session.h"
#include <atomic>
#include <cerrno>
#include <cmath>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <thread>

static void pin(int core, bool idle) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    sched_param none{};
    if (sched_setaffinity(0, sizeof set, &set) || (idle && sched_setscheduler(0, SCHED_IDLE, &none)))
        std::printf("cannot pin to core %d\n", core);
}
// Ask the scheduler to run this thread's core at no less than this share of its capacity, out of 1,024.
static void at_least(u32 share) {
    struct {
        u32 size, policy;
        uint64_t flags;
        int32_t nice;
        u32 priority;
        uint64_t runtime, deadline, period;
        u32 least, most;
    } a{};
    a.size = sizeof a, a.flags = 0x08 | 0x10 | 0x20, a.least = share, a.most = 1024; // Keep the policy, set the clamp.
    if (syscall(__NR_sched_setattr, 0, &a, 0))
        std::printf("no clamp: %s\n", std::strerror(errno));
}
static int setting(const char *name, int otherwise) {
    const char *v = std::getenv(name);
    return v ? std::atoi(v) : otherwise;
}

static std::atomic<bool> hogging{true};

struct Racer {
    NeuronExecution *go = nullptr;
    std::vector<Buffer *> held;
    std::vector<double> times, plain;
    double changing = 0;
    std::string name;
    explicit Racer(const char *path) : name(path) {
        const size_t cut = name.find('@');
        const auto net = whole<char>(name.substr(0, cut).c_str());
        if (net.empty())
            std::printf("FAIL no %s\n", path), _exit(1);
        NeuronModel *model = nullptr;
        NeuronCompilation *c = nullptr;
        TRY(NeuronModel_restoreFromCompiledNetwork(&model, &c, net.data(), net.size()));
        TRY(NeuronExecution_create(c, &go));
        TRY(NeuronExecution_setCacheFlushHint(go, 3));
        TRY(NeuronExecution_setBoostHint(go, 100));
        if (const int v = setting("scenario", NEURON_SYSTEM_SCENARIO_HINT_PERFORMANCE); v >= 0)
            TRY(NeuronExecution_setQosByKind(go, NEURON_QOS_KIND_SYSTEM_SCENARIO_HINT, v));
        if (const int v = setting("ddr", -1); v >= 0)
            TRY(NeuronExecution_setQosByKind(go, NEURON_QOS_KIND_SYSTEM_DDR_BOOST, v));
        if (const int v = setting("cpu", -1); v >= 0)
            TRY(NeuronExecution_setQosByKind(go, NEURON_QOS_KIND_SYSTEM_CPU_BOOST, v));
        if (const int ms = setting("deadline", 0))
            TRY(NeuronExecution_setDeadline(go, ms));
        size_t bytes = 0;
        for (int i = 0; !NeuronCompilation_getInputPaddedSize(c, i, &bytes); ++i)
            TRY(NeuronExecution_setInputFromMemory(go, i, nullptr, buffer(bytes), 0, bytes));
        for (int i = 0; !NeuronCompilation_getOutputPaddedSize(c, i, &bytes); ++i)
            TRY(NeuronExecution_setOutputFromMemory(go, i, nullptr, buffer(bytes), 0, bytes));
        TRY(NeuronExecution_compute(go));
        const auto loads = fresh_loads();
        if (cut != name.npos)
            empty(loads, std::atoi(&name[cut + 1]), name.find(':') == name.npos ? 0 : std::atoi(&name[name.find(':') + 1]));
    }
    // See ZEROS in chat.cpp. They lie behind every input, where the unit can read them.
    static constexpr u32 ZEROS = 65536, ROUNDS = 67;
    void empty(const std::vector<u32 *> &loads, int many, u32 lines) {
        const u32 *some = nullptr;
        for (const u32 *p : loads)
            if (p[56] && p[5] == 2048 && (p[25] & 0xFF) == 0xC5)
                some = p;
        int done = 0;
        for (u32 *p : loads) {
            if (!some || (p[25] & 0xFF) != 0xC5 || done == many)
                continue;
            for (u32 k = 0; k < 9; ++k)
                p[34 + k] = some[56] + (ZEROS + k * ROUNDS * 256) / 32;
            std::fill(p + 43, p + 49, 0), p[45] = 1 << 8, p[25] &= 0xFFFF;
            if (lines)
                p[29] = (lines - 32) << 16 | lines;
            flush(p, 260), ++done;
        }
        settle(), std::printf("%s: %d loads changed\n", name.c_str(), done);
        TRY(NeuronExecution_setBoostHint(go, 99));
    }
    NeuronMemory *buffer(size_t bytes) {
        held.push_back(new Buffer(std::max<size_t>(ZEROS, bytes) / 4096 * 4096 + ZEROS + 8 * ROUNDS * 256 + 4096));
        auto *p = static_cast<char *>(held.back()->lock());
        std::memset(p, 0, held.back()->size);
        for (u32 i = 0; bytes <= ZEROS && i < 8 * ROUNDS * 16; ++i)
            p[ZEROS + i * 16] = i % 16;
        held.back()->unlock();
        return held.back()->memory;
    }
};

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4)
        return std::printf("usage: race ROUNDS RUNS NET...\n"), 2;
    const int rounds = std::atoi(argv[1]), runs = std::atoi(argv[2]);
    const int always = setting("new", 0), half = setting("half", 0);
    const int core = setting("pin", -1), gap = setting("gap", 0), warm = setting("warm", 2);
    std::list<Racer> all;
    for (int i = 3; i < argc; ++i)
        all.emplace_back(argv[i]);
    if (core >= 0)
        pin(core, false);
    if (const int share = setting("fast", 0))
        at_least(share);
    if (const char *cores = std::getenv("cores")) // Digits, such as 7650.
        for (; *cores; ++cores)
            std::thread([c = *cores - '0'] {
                pin(c, true);
                if (const int share = setting("faster", 0))
                    at_least(share);
                for (volatile unsigned n = 0;; n = n + 1)
                    ;
            }).detach();
    if (const char *cores = std::getenv("busy"))
        for (; *cores; ++cores)
            std::thread([c = *cores - '0'] {
                pin(c, false), setpriority(PRIO_PROCESS, gettid(), setting("level", 19));
                for (volatile unsigned n = 0;; n = n + 1)
                    ;
            }).detach();
    for (int k = 0; k < setting("awake", 0); ++k)
        std::thread([=] {
            pin((core < 0 ? 7 : core) - k, setting("nice", 0) == 0);
            if (const int n = setting("nice", 0))
                setpriority(PRIO_PROCESS, gettid(), n);
            for (volatile unsigned n = 0;; n = n + 1)
                ;
        }).detach();
    if (const int mb = setting("hog", 0))
        std::thread([mb] {
            pin(7, false);
            std::vector<uint64_t> much(256 << 17, 1);
            const size_t some = size_t(mb) << 17;
            uint64_t sum = 0;
            double read = 0;
            const double start = now();
            for (size_t i = 0;; i = (i + some) % (much.size() - some)) {
                const double from = now();
                for (size_t k = 0; k < some && hogging; k += 8)
                    sum += much[i + k];
                read += hogging ? mb : 0;
                while (now() < from + 1000)
                    ;
                if (sum == 42 || std::fmod(read, 1000.0 * mb) == 0)
                    std::printf("hog: %.1f GB/s\n", read / (now() - start) * 1e6 / 1e3 * 1.048576);
            }
        }).detach();
    if (const int ms = setting("clocks", 0))
        std::thread([ms] {
            for (;; usleep(ms * 1000)) {
                int mhz[3] = {};
                for (int k = 0, core[3] = {0, 4, 7}; k < 3; ++k) {
                    char path[96];
                    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", core[k]);
                    if (FILE *f = std::fopen(path, "r"))
                        (void)!std::fscanf(f, "%d", &mhz[k]), std::fclose(f);
                }
                std::printf("clocks %d %d %d\n", mhz[0] / 1000, mhz[1] / 1000, mhz[2] / 1000);
            }
        }).detach();
    for (const double until = now() + 1e3 * setting("before", 2000); now() < until;)
        for (Racer &x : all)
            TRY(NeuronExecution_compute(x.go));
    for (int r = 0; r < rounds; ++r)
        for (const int renew = half && r % 2 && !setting("hog", 0) ? 0 : always; Racer &x : all)
            for (int k = (hogging = !half || r % 2 == 0, -warm); k < runs; ++k) {
                const double before = now();
                if (renew == 1)
                    TRY(NeuronExecution_setBoostHint(x.go, k & 1 ? 99 : 100));
                if (renew == 2)
                    TRY(NeuronExecution_setDeadline(x.go, k & 1 ? 20 : 30));
                if (renew == 3)
                    TRY(NeuronExecution_setAbortTime(x.go, k & 1 ? 2000 : 3000));
                if (renew == 4)
                    TRY(NeuronExecution_setQosByKind(x.go, NEURON_QOS_KIND_SYSTEM_CPU_BOOST, k & 1 ? 98 : 99));
                x.changing += now() - before;
                for (const double until = now() + gap; now() < until;)
                    ;
                const double start = now();
                TRY(NeuronExecution_compute(x.go));
                if (k >= 0)
                    (half && r % 2 ? x.plain : x.times).push_back(now() - start);
            }
    double sum = 0;
    for (Racer &x : all) {
        std::vector<double> t = x.times;
        std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end()), sum += t[t.size() / 2];
    }
    std::printf("one run of each: %.1f ms\n", sum / 1e3);
    for (const Racer &x : all) {
        report(x.name.c_str(), x.times);
        if (half && !x.plain.empty())
            report("  without the change", x.plain);
        if (always)
            std::printf("  and %.0f us for the setting\n", x.changing / rounds / (runs + warm));
    }
    std::fflush(stdout);
    _exit(0);
}
