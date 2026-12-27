// A compiled network with its buffers, and the choice of its experts at run time. Shared by layer.cpp and full.cpp.
#pragma once
#include "graph.h"
#include <algorithm>
#include <atomic>
#include <fcntl.h>
#include <map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>

// Write what the CPU holds of a range to memory and forget it. Needed after the CPU writes, before the NPU reads, and also
// after the NPU writes, before the CPU reads. A lock would do so for the whole buffer.
// `flush` starts that for many small ranges, and `settle` waits once for all of them, because waiting is what takes time.
inline void flush(const void *from, size_t bytes) {
#ifdef __aarch64__
    const char *p = static_cast<const char *>(from);
    for (const char *at = reinterpret_cast<const char *>(uintptr_t(p) & ~uintptr_t(63)); at < p + bytes; at += 64)
        asm volatile("dc civac, %0" ::"r"(at) : "memory");
#else
    (void)from, (void)bytes; // Only the compiler of networks runs elsewhere.
#endif
}
inline void settle() {
#ifdef __aarch64__
    asm volatile("dsb sy" ::: "memory");
#endif
}
inline void clean(const void *from, size_t bytes) { flush(from, bytes), settle(); }

// All of a file, or nothing if it cannot be read.
template <class T> std::vector<T> whole(const char *path) {
    std::vector<T> v;
    if (FILE *f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END), v.resize(std::ftell(f) / sizeof(T)), std::rewind(f);
        if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size())
            v.clear();
        std::fclose(f);
    }
    return v;
}

// A file as it lies in the flash, which Android reads when somebody looks at it.
struct OnFlash {
    const char *data = nullptr;
    size_t size = 0;
    explicit OnFlash(const char *path) {
        const int f = open(path, O_RDONLY | O_CLOEXEC);
        struct stat is{};
        void *p = f < 0 || fstat(f, &is) || !is.st_size ? MAP_FAILED : mmap(nullptr, is.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, f, 0);
        if (f >= 0)
            close(f);
        if (p != MAP_FAILED)
            data = static_cast<const char *>(p), size = is.st_size;
    }
    OnFlash(const OnFlash &) = delete;
    ~OnFlash() {
        if (data)
            munmap(const_cast<char *>(data), size);
    }
};

// Where this program may write a file. An app may read the model's folder but not write there, so it names one of its own in OWN.
inline std::string own_file(const std::string &name) {
    const char *own = std::getenv("OWN");
    return own ? std::string(own) + "/" + name : name;
}

// Neuron keeps a copy of most of the network on the heap, which doubles what a program costs. Put a file with the same
// bytes in its place: Android can then drop the pages, and reads them again if anything needs them. The copy lacks the
// start of the network, so find it by a page from the middle. Returns the bytes replaced. No other thread may give large
// memory back meanwhile, because this looks through all of the heap.
inline size_t release(const OnFlash &net, const std::string &path) {
    constexpr size_t PAGE = 4096, LITTLE = 4 << 20;
    if (net.size < LITTLE) // Eleven of them hold 11 MB together, and are mostly zeros, which take seconds to find.
        return 0;
    // A page that repeats itself is found at every other place, and looking there took 19 s of a start. So take one whose bytes
    // are as different as can be.
    size_t middle = net.size / 2, fewest = PAGE + 1;
    for (size_t k = 0; k < 256; ++k) {
        const size_t at = net.size / 4 + net.size / 2 / 256 * k;
        size_t count[256] = {};
        for (size_t i = 0; i < PAGE; ++i)
            ++count[uint8_t(net.data[at + i])];
        if (const size_t most = *std::max_element(count, count + 256); most < fewest)
            fewest = most, middle = at;
    }
    FILE *f = std::fopen("/proc/self/maps", "r");
    char line[512];
    std::vector<std::pair<char *, char *>> regions;
    while (std::fgets(line, sizeof line, f)) {
        uintptr_t from = 0, to = 0;
        size_t inode = 0;
        char mode[8];
        if (std::sscanf(line, "%zx-%zx %7s %*s %*s %zu", &from, &to, mode, &inode) == 4 && !inode && !std::strcmp(mode, "rw-p") &&
            to - from >= net.size / 2)
            regions.push_back({reinterpret_cast<char *>(from), reinterpret_cast<char *>(to)});
    }
    std::fclose(f);
    size_t done = 0;
    for (auto [from, to] : regions)
        for (char *at = from; (at = static_cast<char *>(memmem(at, to - at, net.data + middle, PAGE))); at += PAGE) {
            // How far the copy agrees with the network, to both sides.
            size_t back = 0, ahead = PAGE;
            while (back + PAGE <= middle && at - back >= from + PAGE && !std::memcmp(at - back - PAGE, net.data + middle - back - PAGE, PAGE))
                back += PAGE;
            while (back < middle && at - back > from && at[-1 - ptrdiff_t(back)] == net.data[middle - 1 - back])
                ++back;
            while (middle + ahead + PAGE <= net.size && at + ahead + PAGE <= to && !std::memcmp(at + ahead, net.data + middle + ahead, PAGE))
                ahead += PAGE;
            while (middle + ahead < net.size && at + ahead < to && at[ahead] == net.data[middle + ahead])
                ++ahead;
            if (back == middle) // This one has the start. It is freed already, and the allocator will use its place again.
                continue;
            char *start = at - back;
            start += -uintptr_t(start) % PAGE;
            const size_t bytes = (at + ahead - start) / PAGE * PAGE, skip = middle - (at - start);
            std::string tail = path + ".from" + std::to_string(skip);
            struct stat have{}, now{};
            const auto fits = [&] { return !stat(tail.c_str(), &have) && size_t(have.st_size) == bytes && have.st_mtime >= now.st_mtime; };
            if (stat(path.c_str(), &now) || (!fits() && (tail = own_file(tail), !fits()))) {
                FILE *g = std::fopen(tail.c_str(), "wb");
                if (!g || std::fwrite(net.data + skip, 1, bytes, g) != bytes || std::fclose(g))
                    std::printf("FAIL cannot write %s\n", tail.c_str()), _exit(1);
            }
            const int fd = open(tail.c_str(), O_RDONLY | O_CLOEXEC);
            if (mmap(start, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, fd, 0) != start)
                std::printf("FAIL cannot map %s\n", tail.c_str()), _exit(1);
            close(fd), done += bytes;
            at = start + bytes - PAGE;
        }
    return done;
}

// Do `n` jobs that wait for the flash more than they work, `many` at a time.
template <class F> void at_once(u32 n, u32 many, F job) {
    std::atomic<u32> next{0};
    std::vector<std::thread> threads;
    for (u32 i = 0; i < std::min(n, many); ++i)
        threads.emplace_back([&] {
            for (u32 k; (k = next++) < n;)
                job(k);
        });
    for (std::thread &t : threads)
        t.join();
}

// A compiled network with its buffers, as a plan describes them.
struct Session {
    struct Entry {
        std::string file;
        size_t at, bytes;
        bool in;
        size_t bound = 0;
    };
    NeuronExecution *go = nullptr;
    NeuronCompilation *made = nullptr;
    std::vector<Entry> entries;
    std::map<std::string, Buffer *> buffers;
    std::set<std::string> given; // Buffers that the caller made and filled.
    std::set<int> lists;         // The files of its command lists.

    size_t released = 0;

    // `inside` says where a name of the plan begins, if several of them share a buffer.
    Session(const char *path, const char *plan, std::map<std::string, Buffer *> ready = {}, bool lean = false, const std::map<std::string, size_t> &inside = {}) : Session(path, lean) {
        bind(plan, std::move(ready), inside);
    }
    // Only load the network.
    Session(const char *path, bool lean) {
        const OnFlash net(path);
        const std::set<int> before = dmabufs("APUCB0");
        NeuronModel *model = nullptr;
        TRY(NeuronModel_restoreFromCompiledNetwork(&model, &made, net.data, net.size));
        TRY(NeuronExecution_create(made, &go));
        for (int f : dmabufs("APUCB0"))
            if (!before.count(f))
                lists.insert(f);
        if (lean)
            released = release(net, path);
    }
    // Loaded before anybody asks for them, by file.
    static inline std::multimap<std::string, std::unique_ptr<Session>> early;
    static void open_early(const std::string &path, bool lean = true) { early.emplace(path, std::make_unique<Session>(path.c_str(), lean)); }
    static std::unique_ptr<Session> of(const std::string &path, bool lean = true) {
        const auto one = early.find(path);
        if (one == early.end())
            return std::make_unique<Session>(path.c_str(), lean);
        auto s = std::move(one->second);
        return early.erase(one), std::move(s);
    }
    void bind(const char *plan, std::map<std::string, Buffer *> ready, const std::map<std::string, size_t> &inside = {}) {
        buffers = std::move(ready);
        for (const auto &[key, buffer] : buffers)
            given.insert(key);
        TRY(NeuronExecution_setCacheFlushHint(go, 3));
        TRY(NeuronExecution_setBoostHint(go, 100));
        TRY(NeuronExecution_setQosByKind(go, NEURON_QOS_KIND_SYSTEM_SCENARIO_HINT, NEURON_SYSTEM_SCENARIO_HINT_PERFORMANCE));
        std::map<std::string, size_t> sizes;
        FILE *f = std::fopen(plan, "r");
        char kind[8], name[128];
        size_t at, bytes;
        while (f && std::fscanf(f, "%7s %127s %zu %zu", kind, name, &at, &bytes) == 4)
            entries.push_back({name, at + (inside.count(name) ? inside.at(name) : 0), bytes, kind[0] == 'i'});
        if (f)
            std::fclose(f);
        int input = 0, output = 0;
        for (Entry &e : entries) {
            TRY(e.in ? NeuronCompilation_getInputPaddedSize(made, input++, &e.bound) : NeuronCompilation_getOutputPaddedSize(made, output++, &e.bound));
            // Short rows are padded, so a small entry may need more room. A large one is reported once per row.
            if (e.bytes >= 4096)
                e.bound = e.bytes;
            if (e.bound != e.bytes && std::getenv("NOTES"))
                std::printf("note: %s %s holds %zu bytes, the network binds %zu\n", e.in ? "input" : "output", e.file.c_str(), e.bytes, e.bound);
            struct stat whole{};
            stat(e.file.c_str(), &whole); // A bank may hold more than the network binds.
            sizes[e.file] = std::max({sizes[e.file], e.at + std::max(e.bytes, e.bound), size_t(whole.st_size)});
        }
        for (auto &[key, size] : sizes)
            if (!given.count(key))
                buffers[key] = new Buffer((size + 4095) / 4096 * 4096);
            else if (buffers[key]->size < size)
                std::printf("FAIL %s is too small\n", key.c_str()), _exit(1);
        fill(true);
        input = output = 0;
        for (const Entry &e : entries) {
            NeuronMemory *m = buffers[e.file]->memory;
            TRY(e.in ? NeuronExecution_setInputFromMemory(go, input++, nullptr, m, e.at, e.bound)
                     : NeuronExecution_setOutputFromMemory(go, output++, nullptr, m, e.at, e.bound));
        }
    }
    void fill(bool all) {
        std::set<std::string> done;
        for (const Entry &e : entries) {
            if (!e.in || given.count(e.file) || !done.insert(e.file).second)
                continue;
            // Weights are read once. A state that is also an output must be restored before the checked run.
            bool changes = false;
            for (const Entry &o : entries)
                changes |= !o.in && o.file == e.file;
            if (!all && !changes)
                continue;
            FILE *g = std::fopen(e.file.c_str(), "rb");
            char *p = buffers[e.file]->lock();
            if (e.file == "copy") // The vector unit fills it.
                std::memset(p, 0x33, buffers[e.file]->size);
            else if (!g || !std::fread(p, 1, buffers[e.file]->size, g))
                std::printf("FAIL cannot read %s\n", e.file.c_str()), _exit(1);
            if (g)
                std::fclose(g);
            buffers[e.file]->unlock();
        }
    }
    double compute() {
        const double start = now();
        TRY(NeuronExecution_compute(go));
        return now() - start;
    }
    void save(const char *how) {
        std::set<std::string> saved;
        for (const Entry &e : entries)
            if (!e.in) {
                FILE *g = std::fopen((e.file + ".out").c_str(), saved.insert(e.file).second ? how : "ab");
                char *p = buffers[e.file]->lock();
                std::fwrite(p + e.at, 1, e.bound, g), std::fclose(g), buffers[e.file]->unlock();
            }
    }
};
inline void report(const char *what, std::vector<double> t) {
    std::sort(t.begin(), t.end());
    std::printf("%s: median %.0f, quartiles %.0f and %.0f, best %.0f us (n=%zu)\n", what, t[t.size() / 2], t[t.size() / 4],
                t[t.size() * 3 / 4], t[0], t.size());
}

// Experts below 4 bits, chosen anew before every run by writing the addresses of their weights into the matrix
// unit's command list. The driver keeps that list mapped in this process. `bank` starts with the experts' input, which
// is bound there, so its address in the list tells where the unit sees the bank. The rest is the experts' weights.
//
// The file is u32: experts in the bank, slots, rounds, 3 * slots, then
//   for each expert's load in the network, 3 * slot + matrix and the sizes / 32 of its 8 streams, which identify it
//   3 * 6 words of code table, for gate, up and down
//   for each expert, matrix and stream (9 with the end), offset / 32   for each round and slot, the expert
struct Choice {
    std::vector<u32> c;
    u32 experts, slots, checks, loads;
    const u32 *known, *table, *offset, *pick;
    explicit Choice(const char *path) : c(whole<u32>(path)) {
        if (c.size() < 4)
            std::printf("FAIL no choice\n"), _exit(1);
        experts = c[0], slots = c[1], checks = c[2], loads = c[3];
        known = &c[4], table = known + 9 * loads, offset = table + 18, pick = offset + experts * 27;
    }
};

// The loads of one session's experts. Make it after the session's first run, when its command list exists.
struct Loads {
    static constexpr u32 LOAD = 2 << 7 | 65, INPUT = 56, STREAM = 34, TABLE = 43, DECODER = 25;
    Session &s;
    const Choice &c;
    std::vector<u32 *> at; // The body of each load. With several cores they lie in several programs.
    std::set<int> lists;
    u32 base = 0;
    int serial = 0;
    Loads(Session &session, const Choice &choice) : s(session), c(choice), at(c.loads) {
        // Copies of one network have equal loads, so skip those that belong to an earlier session.
        static std::set<std::pair<int, size_t>> taken;
        u32 twice = 0;
        for (int f : dmabufs("APUCB0")) {
            const size_t bytes = lseek(f, 0, SEEK_END);
            void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
            if (p == MAP_FAILED)
                continue;
            auto *w = static_cast<u32 *>(p);
            bool used = false;
            for (size_t i = 0; i + 66 < bytes / 4; ++i) {
                if (w[i] >> 24 != 0xA5 || (w[i] & 0xFFF) != LOAD)
                    continue;
                u32 *body = w + i + 1;
                for (u32 l = 0; l < c.loads && !taken.count({f, i}); ++l) {
                    bool same = true;
                    for (u32 k = 0; k < 8; ++k)
                        same &= body[STREAM + k + 1] - body[STREAM + k] == c.known[9 * l + 1 + k];
                    if (!same)
                        continue;
                    twice += at[l] != nullptr, at[l] = body, lists.insert(f), used = true;
                    if (c.known[9 * l] % 3 < 2) { // Gate and up read the experts' input.
                        twice += base && body[INPUT] != base;
                        base = body[INPUT];
                    }
                }
                taken.insert({f, i});
                i += 65;
            }
            if (!used)
                munmap(p, bytes);
        }
        const size_t lost = std::count(at.begin(), at.end(), nullptr);
        if (twice || lost)
            std::printf("FAIL %zu of %u loads found, %u in doubt\n", c.loads - lost, c.loads, twice), _exit(1);
    }
    // Where one matrix of an expert lies and how it is coded, as the words of a load.
    struct Part {
        u32 stream[9], table[6], escape;
    };
    // An expert in the bank, from its 27 offsets. One code table holds for all of them, without an escape code.
    void placed(const u32 *offset, Part *part) const {
        for (u32 j = 0; j < 3; ++j) {
            for (u32 k = 0; k < 9; ++k)
                part[j].stream[k] = base + offset[j * 9 + k];
            std::memcpy(part[j].table, c.table + j * 6, sizeof part[j].table), part[j].escape = 0;
        }
    }
    // The expert that was compiled into a slot. Read it before the first write.
    void own(u32 slot, Part *part) const {
        for (u32 i = 0; i < c.loads; ++i)
            if (c.known[9 * i] / 3 == slot) {
                Part &p = part[c.known[9 * i] % 3];
                std::memcpy(p.stream, at[i] + STREAM, sizeof p.stream), std::memcpy(p.table, at[i] + TABLE, sizeof p.table);
                p.escape = at[i][DECODER] & 0xFFFF0000;
            }
    }
    // Let these loads of one slot read an expert. `settle` and `renew` must follow before the next run.
    void write(const std::vector<u32> &some, const Part *parts) {
        for (u32 i : some) {
            const Part &p = parts[c.known[9 * i] % 3];
            std::memcpy(at[i] + STREAM, p.stream, sizeof p.stream), std::memcpy(at[i] + TABLE, p.table, sizeof p.table);
            at[i][DECODER] = (at[i][DECODER] & 0xFFFF) | p.escape;
            flush(at[i], LOAD % 128 * 4);
        }
    }
    // The unit runs the driver's own copy of the list, which it takes anew when a setting changes.
    void renew() {
        TRY(NeuronExecution_setBoostHint(s.go, ++serial & 1 ? 99 : 100));
    }
    // `from(slot)` gives the three parts of the expert for a slot.
    template <class F> void write(F from) {
        for (int f : lists)
            sync(f, DMA_BUF_SYNC_START);
        for (u32 i = 0; i < c.loads; ++i) {
            const Part &p = from(c.known[9 * i] / 3)[c.known[9 * i] % 3];
            std::memcpy(at[i] + STREAM, p.stream, sizeof p.stream), std::memcpy(at[i] + TABLE, p.table, sizeof p.table);
            at[i][DECODER] = (at[i][DECODER] & 0xFFFF) | p.escape;
        }
        for (int f : lists)
            sync(f, DMA_BUF_SYNC_END);
        // The unit runs the driver's own copy of the list, which it renews when a setting changes.
        TRY(NeuronExecution_setBoostHint(s.go, ++serial & 1 ? 99 : 100));
    }
};

// The compressed loads in these command lists. Call it after a session's first run.
inline std::vector<u32 *> loads_in(const std::set<int> &lists) {
    std::vector<u32 *> found;
    for (int f : lists) {
        const size_t bytes = lseek(f, 0, SEEK_END);
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
        if (p == MAP_FAILED)
            continue;
        auto *w = static_cast<u32 *>(p);
        bool used = false;
        for (size_t i = 0; i + 66 < bytes / 4; ++i)
            if (w[i] >> 24 == 0xA5 && (w[i] & 0xFFF) == Loads::LOAD)
                found.push_back(w + i + 1), i += 65, used = true;
        if (!used)
            munmap(p, bytes);
    }
    return found;
}
// Those in lists that appeared since the last call.
inline std::vector<u32 *> fresh_loads() {
    static std::set<int> seen;
    std::set<int> fresh;
    for (int f : dmabufs("APUCB0"))
        if (seen.insert(f).second)
            fresh.insert(f);
    return loads_in(fresh);
}

// The address of a buffer of weights, from what `loads` read in it. A stream begins with one piece of each of its 16
// lanes, in order, and every piece begins with its lane's number. That tells where the first stream lies in the buffer.
inline u32 start_of(int buffer, size_t bytes, const std::vector<u32 *> &loads) {
    const auto *p = static_cast<const char *>(mmap(nullptr, bytes, PROT_READ, MAP_SHARED, buffer, 0));
    std::vector<u32> streams;
    for (const u32 *body : loads)
        streams.insert(streams.end(), body + Loads::STREAM, body + Loads::STREAM + 8);
    const u32 lowest = streams.empty() ? 0 : *std::min_element(streams.begin(), streams.end());
    const auto begins = [&](size_t at) {
        bool yes = at + 256 <= bytes;
        for (u32 i = 0; i < 16 && yes; ++i)
            yes = (p[at + 16 * i] & 15) == char(i);
        return yes;
    };
    for (size_t at = 0; p != MAP_FAILED && !streams.empty() && at < bytes; at += 32) {
        bool all = begins(at);
        for (size_t i = 0; i < streams.size() && all; ++i)
            all = begins(at + size_t(streams[i] - lowest) * 32);
        if (all)
            return munmap(const_cast<char *>(p), bytes), lowest - at / 32;
    }
    std::printf("FAIL cannot find a network's weights in its memory\n"), _exit(1);
}
