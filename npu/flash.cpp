// How long does it take to read experts from the phone's flash, past the page cache?
// usage: flash make FILE MIB, then flash read FILE THREADS EXPERTS ROUNDS [KIB]. Remove FILE afterwards.
// KIB is the size of an expert, a multiple of 4: 1536 in INT4, 856 below 4 bits.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
int main(int c, char **v) {
    if (c < 4)
        return 2;
    if (std::string(v[1]) == "make") {
        int f = open(v[2], O_CREAT | O_TRUNC | O_WRONLY | O_DIRECT, 0600);
        size_t n = std::atoll(v[3]) << 20;
        char *p = nullptr;
        if (f < 0 || posix_memalign((void **)&p, 4096, 8 << 20))
            return perror("make"), 1;
        std::mt19937_64 r(1);
        double a = now();
        for (size_t i = 0; i < n; i += 8 << 20) {
            for (size_t k = 0; k < (8u << 20); k += 8)
                *(uint64_t *)(p + k) = r();
            if (write(f, p, 8 << 20) != 8 << 20)
                return perror("write"), 1;
        }
        fsync(f);
        std::printf("wrote %zu MiB in %.0f ms\n", n >> 20, (now() - a) / 1e3);
        return 0;
    }
    const size_t E = (c > 6 ? std::atoll(v[6]) : 1536) << 10;
    int threads = std::atoi(v[3]), count = std::atoi(v[4]), rounds = std::atoi(v[5]);
    int f = open(v[2], O_RDONLY | O_DIRECT);
    off_t size = lseek(f, 0, SEEK_END);
    if (f < 0)
        return perror("open"), 1;
    std::vector<char *> buf(count);
    for (auto &b : buf) {
        if (posix_memalign((void **)&b, 4096, E))
            return 1;
        memset(b, 1, E);
    }
    std::mt19937 r(7);
    std::vector<double> t;
    std::vector<off_t> at(count);
    std::atomic<int> job{0}, ready{0}, gen{0}, left{0};
    std::atomic<bool> bad{false};
    // Threads stay alive between rounds, spinning, as an engine's would.
    std::vector<std::thread> pool;
    std::atomic<bool> stop{false};
    for (int k = 0; k < threads; ++k)
        pool.emplace_back([&] {
            int seen = 0;
            while (!stop) {
                if (gen == seen) {
                    std::this_thread::yield();
                    continue;
                }
                seen = gen;
                int i;
                while ((i = job++) < count) {
                    if (pread(f, buf[i], E, at[i]) != (ssize_t)E)
                        bad = true;
                    --left;
                }
                ++ready;
            }
        });
    for (int n = 0; n < rounds; ++n) {
        for (auto &a : at)
            a = off_t(r() % (size / E)) * E;
        job = 0;
        left = count;
        ready = 0;
        double a = now();
        ++gen;
        while (left > 0)
            std::this_thread::yield();
        t.push_back(now() - a);
        while (ready < threads)
            std::this_thread::yield();
        usleep(3000);
    }
    stop = true;
    for (auto &p : pool)
        p.join();
    std::sort(t.begin(), t.end());
    std::printf("%d experts, %d threads: median %.0f us, 90%% below %.0f us, %.0f us each, %.1f GB/s%s\n",
                count, threads, t[rounds / 2], t[rounds * 9 / 10], t[rounds / 2] / count,
                count * double(E) / t[rounds / 2] / 1e3, bad ? " BAD" : "");
}
