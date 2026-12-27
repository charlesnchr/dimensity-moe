// Where the time of a launch goes: until the first and the last output are in memory, and until compute() returns. The
// run is on another thread. NeuronExecution_startComputeWithDependencies reports success here but never runs anything.
// usage: launch ROUNDS NET...     each network writes a score first, as those of join.py do
#include "session.h"
#include <atomic>
#include <sched.h>
#include <thread>

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3)
        return std::printf("usage: launch ROUNDS NET...\n"), 2;
    for (int core : {7, 6})
        std::thread([core] {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(core, &set);
            sched_param none{};
            sched_setaffinity(0, sizeof set, &set), sched_setscheduler(0, SCHED_IDLE, &none);
            for (volatile u32 n = 0;; n = n + 1)
                ;
        }).detach();
    for (int a = 2; a < argc; ++a) {
        const auto net = whole<char>(argv[a]);
        NeuronModel *model = nullptr;
        NeuronCompilation *c = nullptr;
        NeuronExecution *go = nullptr;
        TRY(NeuronModel_restoreFromCompiledNetwork(&model, &c, net.data(), net.size()));
        TRY(NeuronExecution_create(c, &go));
        TRY(NeuronExecution_setCacheFlushHint(go, 3));
        TRY(NeuronExecution_setBoostHint(go, 100));
        TRY(NeuronExecution_setQosByKind(go, NEURON_QOS_KIND_SYSTEM_SCENARIO_HINT, NEURON_SYSTEM_SCENARIO_HINT_PERFORMANCE));
        std::vector<Buffer *> outs;
        std::vector<char *> seen;
        std::vector<size_t> sizes;
        size_t bytes = 0;
        for (int i = 0; !NeuronCompilation_getInputPaddedSize(c, i, &bytes); ++i) {
            auto *b = new Buffer((bytes + 4095) / 4096 * 4096);
            std::memset(b->lock(), 0, b->size), b->unlock();
            TRY(NeuronExecution_setInputFromMemory(go, i, nullptr, b->memory, 0, bytes));
        }
        for (int i = 0; !NeuronCompilation_getOutputPaddedSize(c, i, &bytes); ++i) {
            outs.push_back(new Buffer((bytes + 4095) / 4096 * 4096)), seen.push_back(outs.back()->lock()), sizes.push_back(bytes);
            TRY(NeuronExecution_setOutputFromMemory(go, i, nullptr, outs.back()->memory, 0, bytes));
        }
        std::vector<double> plain, first, last, done;
        std::atomic<int> want{0}, did{0};
        std::atomic<double> ended{0};
        std::thread runner([&] {
            for (int k = 0;;) {
                while (want == k)
                    ;
                if (want < 0)
                    return;
                TRY(NeuronExecution_compute(go));
                ended = now(), did = ++k;
            }
        });
        for (int r = -3; r < std::atoi(argv[1]); ++r) {
            double start = now();
            TRY(NeuronExecution_compute(go));
            const double whole_run = now() - start;
            for (size_t i = 0; i < outs.size(); ++i)
                std::memset(seen[i], 0x7F, sizes[i]), clean(seen[i], sizes[i]); // 0x7F7F is no number, so nothing writes it.
            const int k = did;
            start = now(), want = k + 1;
            const auto written = [&](size_t i) {
                for (size_t at : {size_t(0), sizes[i] / 128 * 64, sizes[i] - 64}) {
                    const auto *p = reinterpret_cast<const volatile uint16_t *>(seen[i] + at / 64 * 64);
                    clean(const_cast<uint16_t *>(p), 2);
                    if (*p == 0x7F7F)
                        return false;
                }
                return true;
            };
            while (!written(0) && now() - start < 1e5)
                ;
            const double t2 = now() - start;
            for (size_t i = 0; i < outs.size(); ++i)
                while (!written(i) && now() - start < 1e5)
                    ;
            const double t3 = now() - start;
            while (did == k)
                ;
            const double t4 = ended - start;
            if (r >= 0)
                plain.push_back(whole_run), first.push_back(t2), last.push_back(t3), done.push_back(t4);
        }
        std::printf("%s\n", argv[a]);
        want = -1, runner.join();
        report("  compute()          ", plain), report("  first output there ", first);
        report("  all outputs there  ", last), report("  compute() returned ", done);
    }
    std::fflush(stdout);
    _exit(0);
}
