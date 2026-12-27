// Keeps this program's own memory out of swap.
//
// The experts lie in buffers that Android cannot swap out. What the program and MediaTek's driver keep besides, 60 MB or more,
// it does swap out as soon as memory is short, even in the middle of a reply. Every pass then waits for it to come back, and
// takes twice as long or more. The shell may lock no more than 64 KB. But Android takes what was not used for longest, so a
// thread reads a byte of every page twice a second. That costs about 1% of a small core.
#pragma once
#include "graph.h"
#include <atomic>
#include <cinttypes>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <thread>

class Warm {
    static constexpr size_t PAGE = 4096;
    struct Range {
        uintptr_t from, to;
        bool code; // Of a library. It comes from a file and not from swap, and only what was used before counts.
        std::vector<bool> used;
    };
    std::vector<Range> ranges;
    std::atomic<bool> on{false};
    int pages = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC), sink = memfd_create("warm", MFD_CLOEXEC);
    std::vector<iovec> some;

    void look() {
        std::vector<Range> now;
        FILE *f = std::fopen("/proc/self/maps", "r");
        char line[512];
        while (f && std::fgets(line, sizeof line, f)) {
            uintptr_t from, to;
            unsigned long file;
            char way[5];
            if (std::sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s %*s %*s %lu", &from, &to, way, &file) != 4)
                continue;
            const bool code = file && !std::strcmp(way, "r-xp");
            if (!code && (file || std::strcmp(way, "rw-p")))
                continue;
            now.push_back({from, to, code, {}});
            const auto old = std::find_if(ranges.begin(), ranges.end(), [&](const Range &r) { return r.from == from && r.to == to && r.code == code; });
            now.back().used = old == ranges.end() ? std::vector<bool>((to - from) / PAGE) : std::move(old->used);
        }
        if (f)
            std::fclose(f);
        ranges = std::move(now);
    }
    // The kernel copies the bytes, because it reports a page that is gone by now, where this thread would crash.
    void touch() {
        for (size_t i = 0; i < some.size();) {
            const ssize_t got = pwritev(sink, &some[i], int(std::min<size_t>(some.size() - i, 1024)), 0);
            i += got > 0 ? size_t(got) : 1;
        }
        some.clear();
    }

  public:
    size_t back = 0, rounds = 0; // Pages that had gone.
    double took = 0;

    void round() {
        const double start = now();
        if (rounds++ % 8 == 0)
            look();
        std::vector<uint64_t> state;
        for (Range &r : ranges) {
            state.assign((r.to - r.from) / PAGE, 0);
            if (pread(pages, state.data(), state.size() * 8, off_t(r.from / PAGE * 8)) <= 0)
                continue;
            for (size_t i = 0; i < state.size(); ++i) {
                const bool here = state[i] >> 63, swapped = state[i] >> 62 & 1;
                if (r.code && here)
                    r.used[i] = true;
                if (!here && !swapped && !(r.code && r.used[i]))
                    continue;
                back += !here;
                some.push_back({reinterpret_cast<void *>(r.from + i * PAGE), 1});
                if (some.size() == 1024)
                    touch();
            }
        }
        touch(), took += now() - start;
    }
    // What the program has in memory for itself, and what of it is in swap, in MiB.
    static std::pair<size_t, size_t> own() {
        size_t here = 0, gone = 0;
        char line[128];
        if (FILE *f = std::fopen("/proc/self/status", "r")) {
            while (std::fgets(line, sizeof line, f))
                std::sscanf(line, "RssAnon: %zu", &here), std::sscanf(line, "VmSwap: %zu", &gone);
            std::fclose(f);
        }
        return {here >> 10, gone >> 10};
    }
    // From now on, until `rest`. The first round begins at once and brings back what has gone meanwhile.
    void keep() { on = true, on.notify_all(); }
    void rest() { on = false; }
    void start() {
        std::thread([this] {
            cpu_set_t small;
            CPU_ZERO(&small);
            for (int core = 0; core < 4; ++core)
                CPU_SET(core, &small);
            sched_setaffinity(0, sizeof small, &small);
            for (;; usleep(500000))
                on.wait(false), round();
        }).detach();
    }
};
