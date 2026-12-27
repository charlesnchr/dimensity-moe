// Take a compiled network apart in memory: its command lists, its constants, and which words point where. The driver fills in
// the addresses when it loads a network, and the compiled file does not say what they will be. steps.py works out from this
// how one network can run any layer.
// usage: take NET PLAN OUT entries       OUT.words and OUT.small, and which words point at each input and output
//        take NET PLAN OUT pool          the same without inputs and outputs, and all constants as OUT.pool
//        take join RECIPE OUT            pieces of files, one after another. RECIPE has a line for each: FILE OFFSET BYTES,
//                                       where the file `-` gives zeros
//
// OUT.words is u32: lists, the address of the constants / 32, their bytes / 32, inputs and outputs, then the length of every
// list and all lists. For each input and output in the plan's order follow a count and that many times list, word, and
// (address - its lowest address) / 32. Last come the number of pieces of OUT.small, and for each its first address and length,
// both / 32. OUT.small holds all constants but the compressed matrices of 32 KB and more.
#include "session.h"

static void put(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(data, 1, bytes, f) != bytes || std::fclose(f))
        std::printf("FAIL cannot write %s\n", path.c_str()), _exit(1);
}

static int join(const char *recipe, const char *out) {
    FILE *f = std::fopen(recipe, "r"), *to = std::fopen(out, "wb");
    char name[256];
    size_t at, bytes, all = 0;
    std::vector<char> piece;
    while (f && to && std::fscanf(f, "%255s %zu %zu", name, &at, &bytes) == 3) {
        FILE *from = std::fopen(name[0] == '-' ? "/dev/zero" : name, "rb");
        piece.resize(bytes);
        if (!from || std::fseek(from, at, SEEK_SET) || std::fread(piece.data(), 1, bytes, from) != bytes || std::fwrite(piece.data(), 1, bytes, to) != bytes)
            std::printf("FAIL %s at %zu\n", name, at), _exit(1);
        std::fclose(from), all += bytes;
    }
    if (!f || !to || std::fclose(to))
        return std::printf("FAIL cannot join\n"), 1;
    return std::printf("joined %zu bytes\n", all), 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 4 && !std::strcmp(argv[1], "join"))
        return join(argv[2], argv[3]);
    if (argc < 5)
        return std::printf("usage: take NET PLAN OUT entries|pool, or take join RECIPE OUT\n"), 2;
    const std::set<int> lists_before = dmabufs("APUCB0"), pools_before = dmabufs("APUBUF0");
    std::map<std::string, size_t> sizes;
    FILE *f = std::fopen(argv[2], "r");
    char kind[8], name[128];
    size_t at, bytes;
    while (f && std::fscanf(f, "%7s %127s %zu %zu", kind, name, &at, &bytes) == 4)
        sizes[name] = std::max(sizes[name], at + bytes + 65536);
    std::map<std::string, Buffer *> buffers;
    for (const auto &[key, room] : sizes)
        buffers[key] = new Buffer((room + 4095) / 4096 * 4096), std::memset(buffers[key]->lock(), 0, room), buffers[key]->unlock();
    Session s(argv[1], argv[2], buffers);
    s.compute();
    const auto loads = fresh_loads();
    int pool = -1;
    off_t size = 0;
    for (int g : dmabufs("APUBUF0"))
        if (const off_t n = lseek(g, 0, SEEK_END); !pools_before.count(g) && n > size)
            size = n, pool = g;
    const u32 base = start_of(pool, size, loads);
    std::vector<std::pair<const u32 *, size_t>> lists;
    for (int f : dmabufs("APUCB0"))
        if (!lists_before.count(f)) {
            const size_t n = lseek(f, 0, SEEK_END);
            if (const void *p = mmap(nullptr, n, PROT_READ, MAP_SHARED, f, 0); p != MAP_FAILED)
                lists.push_back({static_cast<const u32 *>(p), n / 4});
        }
    std::vector<u32> out{u32(lists.size()), base, u32(size / 32), u32(argv[4][0] == 'e' ? s.entries.size() : 0)};
    for (auto [w, n] : lists)
        out.push_back(n);
    for (auto [w, n] : lists)
        out.insert(out.end(), w, w + n);
    // Bind one input or output after another to a second buffer. The words that change point at it.
    u32 ins = 0, outs = 0;
    for (const Session::Entry &e : s.entries) {
        const u32 i = e.in ? ins++ : outs++;
        if (argv[4][0] != 'e')
            continue;
        const auto bind = [&](NeuronMemory *m, size_t at) {
            TRY(e.in ? NeuronExecution_setInputFromMemory(s.go, i, nullptr, m, at, e.bound) : NeuronExecution_setOutputFromMemory(s.go, i, nullptr, m, at, e.bound));
            s.compute();
        };
        std::vector<std::vector<u32>> old;
        for (auto [w, n] : lists)
            old.push_back({w, w + n});
        static std::map<size_t, Buffer *> others;
        Buffer *&other = others[(e.bound + 4095) / 4096 * 4096];
        if (!other)
            other = new Buffer((e.bound + 4095) / 4096 * 4096);
        bind(other->memory, 0);
        std::vector<std::array<u32, 3>> found;
        u32 low = ~0u;
        for (u32 l = 0; l < lists.size(); ++l)
            for (u32 k = 0; k < lists[l].second; ++k)
                if (lists[l].first[k] != old[l][k])
                    found.push_back({l, k, lists[l].first[k]}), low = std::min(low, lists[l].first[k]);
        out.push_back(found.size());
        for (const auto &[l, k, w] : found)
            out.insert(out.end(), {l, k, w - low});
        bind(s.buffers.at(e.file)->memory, e.at);
        for (u32 l = 0; l < lists.size(); ++l)
            if (std::memcmp(lists[l].first, old[l].data(), lists[l].second * 4))
                std::printf("note: entry %zu left list %u changed\n", size_t(&e - &s.entries[0]), l);
    }
    const auto *all = static_cast<const char *>(mmap(nullptr, size, PROT_READ, MAP_SHARED, pool, 0));
    if (all == MAP_FAILED)
        return std::printf("FAIL cannot read the constants\n"), 1;
    std::map<u32, u32> streams; // Where each compressed matrix begins and ends, but for the smallest, which count as constants.
    for (const u32 *body : loads)
        if (body[Loads::STREAM + 8] - body[Loads::STREAM] >= 1000)
            streams[body[Loads::STREAM]] = body[Loads::STREAM + 8];
    std::vector<char> small;
    std::vector<u32> pieces;
    streams[base + u32(size / 32)] = 0;
    u32 from = base;
    for (const auto &[first, end] : streams) {
        if (first > from)
            pieces.insert(pieces.end(), {from, first - from}), small.insert(small.end(), all + size_t(from - base) * 32, all + size_t(first - base) * 32);
        from = std::max(from, end);
    }
    out.push_back(pieces.size() / 2), out.insert(out.end(), pieces.begin(), pieces.end());
    put(std::string(argv[3]) + ".words", out.data(), out.size() * 4), put(std::string(argv[3]) + ".small", small.data(), small.size());
    if (argv[4][0] == 'p')
        put(std::string(argv[3]) + ".pool", all, size);
    std::printf("%s: %zu lists, constants of %.1f MB at %x, %zu loads\n", argv[1], lists.size(), size / 1e6, base, loads.size());
    std::fflush(stdout);
    _exit(0);
}
