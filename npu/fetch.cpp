// What it costs to bring one expert from flash to where the NPU reads it, step by step.
// usage: fetch FILE BYTES COUNT      FILE holds experts of BYTES each, of which COUNT random ones are read in every way
#include "session.h"
#include <atomic>
#include <random>
#include <sched.h>
#include <thread>

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc != 4)
        return std::printf("usage: fetch FILE BYTES COUNT\n"), 2;
    const size_t size = std::atoll(argv[2]);
    const u32 count = std::atoi(argv[3]);
    const int direct = open(argv[1], O_RDONLY | O_DIRECT | O_CLOEXEC), cached = open(argv[1], O_RDONLY | O_CLOEXEC);
    const size_t experts = lseek(direct, 0, SEEK_END) / size;
    Buffer bank(count * size);
    char *to = bank.lock();
    void *raw = nullptr;
    if (posix_memalign(&raw, 4096, size))
        return 1;
    char *copy = static_cast<char *>(raw);
    std::memset(copy, 1, size), std::memset(to, 1, count * size);
    std::mt19937 random(7);
    const auto at = [&] { return off_t(random() % experts) * size; };
    const auto measure = [&](const char *what, auto f) {
        std::vector<double> t;
        for (u32 i = 0; i < count; ++i) {
            const double start = now();
            f(i);
            t.push_back(now() - start);
        }
        report(what, t);
    };
    const auto check = [](ssize_t got, size_t want) {
        if (got != ssize_t(want))
            std::printf("FAIL read %zd\n", got), _exit(1);
    };
    for (const bool awake : {false, true}) {
        if (awake) {
            std::printf("two cores kept awake\n");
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
        }
        measure("direct read", [&](u32) { check(pread(direct, copy, size, at()), size); });
        measure("copy", [&](u32 i) { std::memcpy(to + i * size, copy, size); });
        measure("clean", [&](u32 i) { clean(to + i * size, size); });
        std::vector<off_t> same;
        measure("cached read, first time", [&](u32 i) { same.push_back(at()), check(pread(cached, to + i * size, size, same[i]), size); });
        measure("clean", [&](u32 i) { clean(to + i * size, size); });
        measure("cached read, again", [&](u32 i) { check(pread(cached, to + i * size, size, same[i]), size); });
        measure("clean", [&](u32 i) { clean(to + i * size, size); });
        for (u32 parts : {2, 4, 8}) {
            std::atomic<u32> round{0}, left{0};
            std::atomic<bool> stop{false};
            off_t from = 0;
            u32 slot = 0;
            const size_t each = (size / parts + 4095) / 4096 * 4096;
            const auto piece = [&](u32 k, char *mine) {
                const size_t first = k * each, bytes = std::min(each, size - first);
                check(pread(direct, mine, bytes, from + first), bytes);
                std::memcpy(to + slot * size + first, mine, bytes), clean(to + slot * size + first, bytes);
                --left;
            };
            std::vector<std::thread> threads;
            for (u32 k = 1; k < parts; ++k)
                threads.emplace_back([&, k] {
                    void *p = nullptr;
                    if (posix_memalign(&p, 4096, each))
                        _exit(1);
                    for (u32 seen = 0;;) {
                        while (round == seen && !stop)
                            std::this_thread::yield();
                        if (stop)
                            return;
                        seen = round, piece(k, static_cast<char *>(p));
                    }
                });
            const std::string what = "all of it in " + std::to_string(parts) + " pieces, threads waiting awake";
            measure(what.c_str(), [&](u32 i) {
                from = at(), slot = i, left = parts, ++round;
                piece(0, copy);
                while (left)
                    std::this_thread::yield();
            });
            stop = true;
            for (auto &t : threads)
                t.join();
        }
    }
    // As in a reply: a read now and then. A small read every so often may keep the flash from falling asleep.
    std::atomic<int> pause{0};
    std::thread([&] {
        void *p = nullptr;
        if (posix_memalign(&p, 4096, 4096))
            _exit(1);
        for (off_t i = 0;; i = (i + 7919) % experts)
            if (const int us = pause)
                check(pread(direct, p, 4096, i * size), 4096), usleep(us);
            else
                usleep(500);
    }).detach();
    for (int us : {0, 100, 300, 1000, 0, 100})
        for (int gap : {0, 5000}) {
            pause = us;
            usleep(2000);
            std::vector<double> t;
            for (u32 i = 0; i < count; ++i) {
                for (const double until = now() + gap; now() < until;)
                    ;
                const double start = now();
                check(pread(direct, copy, size, at()), size);
                t.push_back(now() - start);
            }
            const std::string what = "direct read, " + std::to_string(gap) + " us apart, a small read every " + std::to_string(us) + " us";
            report(what.c_str(), t);
        }
    std::fflush(stdout);
    _exit(0);
}
