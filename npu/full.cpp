// Hold many layers with their experts in memory at once, and run them in turn with new experts every time.
// usage: full NET PLAN CHOICE FILL PASSES FLOOR
//
// NET is a `step:N` network with its choice, as compact.py makes them. Every layer is a copy of it with a bank of its
// own, because only one real layer is needed to learn what 40 cost. FILL is u32: layers L, places P for experts in
// each, checks, then for each layer and place, which of the real experts lies there, then for each check, layer and
// slot, the place to read. The last places are the experts that were compiled into the network. Loading stops when Android has less than FLOOR MiB available.
#include "session.h"
#include <memory>

static size_t available() {
    size_t kb = 0;
    char line[128];
    FILE *f = std::fopen("/proc/meminfo", "r");
    while (std::fgets(line, sizeof line, f) && !std::sscanf(line, "MemAvailable: %zu", &kb))
        ;
    std::fclose(f);
    return kb >> 10;
}

struct Held {
    std::unique_ptr<Buffer> bank;
    std::unique_ptr<Session> s;
    std::unique_ptr<Loads> loads;
    std::vector<Loads::Part> parts; // 3 for each place
    const u32 *source;              // the real expert in each place
};

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc != 7)
        return std::printf("usage: full NET PLAN CHOICE FILL PASSES FLOOR\n"), 2;
    const Choice c(argv[3]);
    const auto fill = whole<u32>(argv[4]);
    const u32 layers = fill.at(0), places = fill.at(1), checks = fill.at(2), slots = c.slots;
    const u32 *source = &fill[3], *pick = source + layers * places;
    const int passes = std::atoi(argv[5]);
    const size_t floor = std::atoi(argv[6]);
    const auto real = whole<char>("bank.bin"), scales = load<char>("table.bin", c.experts * 6144);
    const u32 front = c.offset[0]; // The first 64 KiB hold the experts' input.

    std::vector<Held> held(layers);
    std::map<std::string, Buffer *> common;
    const size_t before = available();
    std::printf("available before: %zu MiB\n", before);
    size_t weights = 0;
    double start = now();
    for (u32 l = 0; l < layers; ++l) {
        Held &h = held[l];
        h.source = source + l * places;
        u32 end = front;
        std::vector<u32> offset; // 27 for each expert in the bank
        for (u32 p = 0; p < places - slots; ++p) {
            const u32 *from = c.offset + h.source[p] * 27;
            for (u32 k = 0; k < 27; ++k)
                offset.push_back(from[k] - from[0] + end);
            end = (offset.back() + 7) / 8 * 8; // Start each expert on 256 bytes.
        }
        const size_t bytes = size_t(end) * 32;
        if (available() < floor + (bytes >> 20) + 64)
            return std::printf("STOP before layer %u: %zu MiB available\n", l, available()), 3;
        h.bank = std::make_unique<Buffer>((bytes + 4095) / 4096 * 4096);
        char *to = h.bank->lock();
        std::memcpy(to, real.data(), size_t(front) * 32);
        for (u32 p = 0; p < places - slots; ++p) {
            const u32 *from = c.offset + h.source[p] * 27;
            std::memcpy(to + size_t(offset[p * 27]) * 32, &real[size_t(from[0]) * 32], size_t(from[26] - from[0]) * 32);
        }
        h.bank->unlock();
        weights += bytes;
        auto ready = common;
        ready["bank.bin"] = h.bank.get();
        h.s = std::make_unique<Session>(argv[1], argv[2], ready, true);
        for (const auto &e : h.s->entries) // Inputs and outputs are shared. Each layer keeps a DeltaNet state of its own.
            if (e.file != "bank.bin" && e.file.find(".state") == std::string::npos)
                common[e.file] = h.s->buffers[e.file];
        h.s->compute();
        h.loads = std::make_unique<Loads>(*h.s, c);
        h.parts.resize(3 * places);
        for (u32 p = 0; p < places - slots; ++p)
            h.loads->placed(&offset[p * 27], &h.parts[3 * p]);
        for (u32 k = 0; k < slots; ++k)
            h.loads->own(k, &h.parts[3 * (places - slots + k)]);
        if (l < 3 || l % 8 == 7 || l + 1 == layers)
            std::printf("layer %u: experts %zu MiB so far, %zu MiB of heap released, %zu MiB available\n", l, weights >> 20,
                        h.s->released >> 20, available());
    }
    std::printf("loaded %u layers and %zu experts, %.2f GiB of them in banks, in %.1f s\n", layers, size_t(layers) * places,
                weights / double(1 << 30), (now() - start) / 1e6);

    const auto step = [&](u32 l, const u32 *who, std::vector<double> &writing, std::vector<double> &running) {
        Held &h = held[l];
        const double start = now();
        Buffer *scale = h.s->buffers["now.bin"];
        char *to = scale->lock();
        for (u32 k = 0; k < slots; ++k)
            std::memcpy(to + k * 6144, &scales[h.source[who[k]] * 6144], 6144);
        scale->unlock();
        h.loads->write([&](u32 slot) { return &h.parts[3 * who[slot]]; });
        writing.push_back(now() - start);
        running.push_back(h.s->compute());
    };
    std::vector<double> write1, run1, write2, run2, pass;
    for (int r = 0; r < 100; ++r)
        step(0, pick + (r % checks * layers + r % layers) * slots, write1, run1);
    for (int r = 0; r < passes; ++r) {
        start = now();
        for (u32 l = 0; l < layers; ++l)
            step(l, pick + (r % checks * layers + l) * slots, write2, run2);
        pass.push_back(now() - start);
    }
    report("one layer again and again, choosing", write1), report("  running", run1);
    report("all layers in turn, choosing", write2), report("  running", run2), report("  a pass", pass);
    // Every layer once per check, with its outputs saved.
    for (u32 r = 0; r < checks; ++r)
        for (u32 l = 0; l < layers; ++l) {
            Session &s = *held[l].s;
            for (const auto &e : s.entries)
                if (!e.in)
                    std::memset(s.buffers[e.file]->lock(), 0x55, s.buffers[e.file]->size), s.buffers[e.file]->unlock();
            step(l, pick + (r * layers + l) * slots, write1, run1);
            s.save(r || l ? "ab" : "wb");
        }
    std::printf("available at the end: %zu MiB\n", available());
    std::fflush(stdout);
    _exit(0);
}
