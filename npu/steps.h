// One loaded network for all layers of a kind. steps.py makes the networks and their maps.
//
// Two layers' networks differ only in addresses and in the code tables of their matrices. So before a run the program writes
// the addresses of the layer that comes next into the command list, together with those of its experts. The driver sends a
// new copy of the list with the run.
//
// Networks for other numbers of tokens and slots differ in their commands too. But a loaded network runs whatever its lists
// say, so a few of them, the hosts, also run the programs of the others. Those are files that steps.py makes.
#pragma once
#include "session.h"
#include <array>
#include <functional>
#include <numeric>
#include <random>

// Buffers that all layers use lie in one, so that a network has to be shown only that.
struct Common {
    std::map<std::string, size_t> at;
    size_t size = 0;
    Buffer *buffer = nullptr;
    char *held = nullptr;
    void add(const std::string &name, size_t bytes) { at[name] = size, size += (bytes + 4095) / 4096 * 4096; }
    void open() {
        buffer = new Buffer(size), held = buffer->lock(), std::memset(held, 0, size), clean(held, size);
        size_t bytes = 0;
        for (const auto &[name, n] : little)
            aside_at[name] = bytes, bytes += (n + 4095) / 4096 * 4096;
        aside = new Buffer(bytes + 4096);
    }
    // A network with 56 slots has 224 inputs for them. The driver cleans the CPU's cache of the whole buffer whenever it is
    // given one, 0.27 ms for each MB, and that took half of the time that all networks need. The program writes the addresses
    // of these inputs before every run anyway, so while a network loads they are in a small buffer.
    std::map<std::string, size_t> little, aside_at;
    Buffer *aside = nullptr;
    // Memory for programs that Android cannot swap out.
    char *next = nullptr;
    size_t left = 0;
    u32 *take(size_t words) {
        const size_t bytes = (words * 4 + 63) / 64 * 64;
        if (bytes > left)
            left = std::max<size_t>(bytes, 4 << 20), next = (new Buffer(left))->lock();
        left -= bytes;
        return reinterpret_cast<u32 *>(std::exchange(next, next + bytes));
    }
};

// Everything that one step needs of its own lies in two buffers, or three. One has the state of the layer or its cache, what the last
// pass left behind, and the constants. The other has a block of zeros for unused slots, and the experts of the layer before
// with their scales. They are apart because the kernel keeps 10 KB of notes for every MB that a network is shown, and most
// networks for prompts need no experts.
struct Arena {
    static constexpr u32 ROUNDS = 67, ZEROS = 8 * ROUNDS * 256, SCALES = 6144; // The bytes of a slot's zeros, and of an expert's scales.
    Buffer *buffer = nullptr, *experts = nullptr;
    char *held = nullptr, *held_experts = nullptr;
    size_t own = 0, kept = 0, dense = 0, places = 0; // Where the parts begin.
    // For long texts `own` has what an attention layer's network sees, and then the matrix it chooses with. The whole cache lies
    // apart, because only one network for prompts reads it.
    size_t index = 0;
    Buffer *cache = nullptr;
    char *held_cache = nullptr;
    // Zeros take one bit each. A stream is then 67 rounds of 16 lanes, each piece with its lane's number and 124 bits of
    // zero. It is the same for all streams of all three matrices, so everything unused reads these few KB.
    void open(size_t own_bytes, size_t kept_bytes, size_t dense_bytes, size_t experts_bytes, size_t cache_bytes) {
        const auto up = [](size_t n) { return (n + 4095) / 4096 * 4096; };
        kept = own + up(own_bytes), dense = kept + up(kept_bytes), places = up(ZEROS);
        buffer = new Buffer(dense + up(dense_bytes) + 4096), held = buffer->lock();
        std::memset(held, 0, dense), clean(held, dense);
        if (cache_bytes)
            cache = new Buffer(cache_bytes), held_cache = cache->lock(), std::memset(held_cache, 0, cache_bytes), clean(held_cache, cache_bytes);
        if (!experts_bytes)
            return;
        experts = new Buffer(places + experts_bytes + 4096), held_experts = experts->lock();
        std::memset(held_experts, 0, places);
        for (u32 i = 0; i < ZEROS / 16; ++i)
            held_experts[i * 16] = i % 16;
        clean(held_experts, places);
    }
    static Loads::Part nothing() {
        Loads::Part p{};
        for (u32 k = 0; k < 9; ++k)
            p.stream[k] = k * ROUNDS * 256 / 32;
        p.table[2] = 1 << 8; // The values 0 and 1, with codes of one bit.
        return p;
    }
};

// A loaded network.
struct Host {
    struct Seen {
        u32 base, experts; // The addresses / 32 at which it sees both buffers.
        const Arena *arena;
        std::vector<u32> more; // The same for the buffers with further experts.
    };
    struct List {
        u32 *words;
        size_t size, longest, filled; // `longest` is its own program, and the driver tells the unit to read no further.
    };
    std::string name, kind;
    std::unique_ptr<Session> session;
    std::vector<List> lists; // The programs of the cores, longest first.
    std::map<u32, Seen> sees; // By step.
    u32 sees_common = 0;
    int serial = 0;
    const void *holds = nullptr; // Whose program is in the lists.
};

// Where the last command of a program ends.
inline size_t length_of(const u32 *words, size_t size) {
    size_t end = 0;
    for (size_t i = 0; i < size;)
        if (words[i] >> 24 == 0xA5)
            end = i += 1 + (words[i] & 127);
        else
            ++i;
    return end;
}

class Shared {
  public:
    // The same order as SYMBOLS in steps.py.
    enum Symbol { R_IN, R_OUT, X_IN, X_OUT, SHARE_IN, SHARE_OUT, GIVEN, SCALES, OWN, KEPT, SCORE, COSINE, SINE, EMPTY, TAP, WORDS_, PAST_, LATELY, HIDDEN, SCORES, ROWS_IN, ROWS_OUT, R_MID, X_MID, SHARE_MID, ASKED, INDEX, MASK, SYMBOLS };
    static constexpr const char *NAMES[] = {"r0", "r1", "x0", "x1", "share0", "share1", "given", "scales", "own", "kept", "score", "cosine", "sine", "empty", "tap", "words", "past", "lately", "hidden", "scores", "rows0.in", "rows0.out", "r2", "x2", "share2", "asked", "index", "mask"};
    std::string name;
    u32 tokens = 0, slots = 0;
    double took = 0;
    u32 runs = 0;

    // Make room for what these networks' programs need besides. The hosts come first in `names` after this.
    static void prepare(Common &common, std::vector<std::string> &names) {
        size_t scratch = 0, numbers = 0;
        std::map<std::string, bool> carried;
        for (const std::string &n : names) {
            u32 head[5] = {};
            if (FILE *f = std::fopen((n + ".program").c_str(), "rb"))
                carried[n] = std::fread(head, 4, 5, f) == 5, std::fclose(f);
            scratch = std::max(scratch, in_pages(head[3])), numbers += in_pages(head[4]);
        }
        common.add("scratch", scratch), common.add("numbers", numbers);
        std::stable_sort(names.begin(), names.end(), [&](const auto &a, const auto &b) { return carried[a] < carried[b]; });
    }
    // Loads the network, or finds a host for it among `hosts` if it has a program.
    // Those for prompts, which use rows0.in or rows1.in and so on, may be put into a certain host.
    Shared(const std::string &file, Common &c, std::vector<std::shared_ptr<Host>> &hosts, u32 rows = 0) : name(file), common(c), copy_of_rows(rows) {
        map = whole<u32>((name + ".map").c_str());
        if (map.size() < 7)
            std::printf("FAIL no %s.map\n", name.c_str()), _exit(1);
        const u32 *m = map.data();
        tokens = m[0], slots = m[1];
        const u32 steps = m[2], into = m[3], words = m[4], matrices = m[5], count = m[6];
        const u32 *sizes = m + 7, *numbers = sizes + count, *experts = numbers + steps, *entry = experts + 6 * slots, *word = entry + 4 * into, *load = word + 3 * words;
        values = load + 2 * matrices;
        if (map.size() != size_t(values - m) + size_t(steps) * (words + 16 * matrices))
            std::printf("FAIL %s.map has the wrong size\n", name.c_str()), _exit(1);
        const std::vector<std::pair<const u32 *, u32>> loads{{experts, 3 * slots}, {load, matrices}};
        std::vector<u32 *> list(count); // Where the words of the map's lists will be, and where they can be read now.
        std::vector<const u32 *> copy(count);
        if (const auto program = whole<u32>((name + ".program").c_str()); !program.empty())
            carried(program, count, hosts, list, copy);
        else
            loaded(count, sizes, loads, entry, into, hosts, list, copy);
        const auto at = [&](const u32 *where) {
            if (where[0] >= count || !list[where[0]] || where[1] >= sizes[where[0]])
                std::printf("FAIL %s: list %u was not found\n", name.c_str(), where[0]), _exit(1);
            return list[where[0]] + where[1];
        };
        const auto value = [&](const u32 *where) { return copy[where[0]][where[1]]; };
        for (const auto &[from, n] : loads)
            for (u32 i = 0; i < n; ++i)
                if ((from == experts ? expert : matrix).push_back(at(from + 2 * i)); !is_load(copy[from[2 * i]] + from[2 * i + 1]))
                    std::printf("FAIL %s: its map and its program do not belong together\n", name.c_str()), _exit(1);
        scales.resize(slots);
        const bool own = host->holds == this;
        u32 sees_aside = 0;
        for (u32 i = 0; i < into; ++i, entry += 4) {
            const Word w{at(entry), entry[2], entry[3]};
            const auto away = common.aside_at.find(NAMES[w.symbol]);
            const bool apart = own && away != common.aside_at.end();
            u32 &sees = apart ? sees_aside : host->sees_common;
            if (w.symbol == SCALES)
                scales[w.offset / 192].push_back({w.at, SCALES, w.offset % 192});
            else
                inputs.push_back(w);
            // Every address must be the one that the plan asked for.
            const u32 start = value(entry) - w.offset - u32((apart ? away->second : common.at.at(NAMES[w.symbol])) / 32);
            if (own && !sees)
                sees = start;
            if (own && start != sees)
                std::printf("FAIL %s: word %u of its map is not the address of %s\n", name.c_str(), i, NAMES[w.symbol]), _exit(1);
        }
        const u32 *first = word;
        for (u32 i = 0; i < words; ++i, word += 3) {
            constant.push_back(at(word));
            if (value(word) - word[2] != value(first) - first[2])
                std::printf("FAIL %s: word %u is not the address of its constant\n", name.c_str(), i), _exit(1);
        }
        for (u32 i = 0; i < steps; ++i)
            row[numbers[i]] = i;
        std::set<uintptr_t> touched;
        const auto touch = [&](const u32 *p, u32 count) {
            for (uintptr_t a = uintptr_t(p) / 64; a <= uintptr_t(p + count - 1) / 64; ++a)
                touched.insert(a);
        };
        for (const auto *some : {&expert, &matrix})
            for (const u32 *body : *some)
                touch(body + Loads::DECODER, 1), touch(body + Loads::STREAM, Loads::TABLE + 6 - Loads::STREAM);
        for (const Word &w : inputs)
            touch(w.at, 1);
        for (const auto &some : scales)
            for (const Word &w : some)
                touch(w.at, 1);
        for (const u32 *w : constant)
            touch(w, 1);
        for (uintptr_t a : touched)
            lines.push_back(reinterpret_cast<const char *>(a * 64));
    }
    bool is_host() const { return hosting; }
    const std::shared_ptr<Host> &its_host() const { return host; }

    // Show the network the buffers of a step. It keeps seeing them after the input gets another one. Only for hosts, and
    // before the first step runs.
    void meet(u32 step, const Arena &arena) {
        host->sees[step] = {show(arena.buffer), arena.experts && slots ? show(arena.experts) : 0, &arena, {}};
    }
    // The same for a buffer with further experts.
    void meet_more(u32 step, const Buffer *b) {
        if (host->sees.count(step) && slots)
            host->sees[step].more.push_back(show(b));
    }

    // Forget the last of a step's further buffers.
    void forget_last(u32 step) {
        if (const auto s = host->sees.find(step); s != host->sees.end() && !s->second.more.empty())
            s->second.more.pop_back();
    }
    // The driver holds on to the buffer that it was shown last. Show it one that stays, before the first step runs.
    void let_go() { show(common.buffer); }
    // Between texts a network may be shown further buffers too. That is a run like any other, and must not write where a step
    // keeps something, nor read experts that have gone. So bring back what the lists had before the first step.
    void blank() {
        const auto mine = std::find_if(row.begin(), row.end(), [&](const auto &r) { return host->sees.count(r.first); }); // It sees steps of other networks too.
        if (mine == row.end())
            std::printf("FAIL %s serves no step\n", name.c_str()), _exit(1);
        aim(mine->first, 0);
        const auto none = Arena::nothing();
        const Loads::Part three[3] = {none, none, none};
        for (u32 k = 0; k < slots; ++k)
            seat(k, three, 0, 0);
        for (const Word &w : inputs)
            if (w.symbol == OWN || w.symbol == KEPT || w.symbol == INDEX || w.symbol == TAP)
                *w.at = host->sees_common + common.at.at(NAMES[w.symbol]) / 32 + w.offset;
        for (const char *line : lines)
            flush(line, 1);
        settle();
        TRY(NeuronExecution_setBoostHint(host->session->go, ++host->serial & 1 ? 99 : 100));
    }

    // Write the addresses of a step. `tap` is the place among the drafter's inputs, or the spare one.
    void aim(u32 step, u32 tap) {
        install(), this->step = step;
        const Host::Seen &seen = host->sees.at(step);
        const u32 base = seen.base;
        const Arena *arena = seen.arena;
        here = &seen;
        u32 start[SYMBOLS];
        for (u32 s = 0; s < SYMBOLS; ++s)
            start[s] = host->sees_common + common.at.at(NAMES[s]) / 32;
        if (copy_of_rows)
            start[ROWS_IN] = host->sees_common + common.at.at("rows1.in") / 32, start[ROWS_OUT] = host->sees_common + common.at.at("rows1.out") / 32;
        if (step % 2 == 0) // An even step reads what an odd one wrote.
            for (u32 s : {R_IN, X_IN, SHARE_IN})
                std::swap(start[s], start[s + 1]);
        start[INDEX] = base + arena->index / 32, start[OWN] = base + arena->own / 32, start[KEPT] = base + arena->kept / 32, start[TAP] += tap * TAP_BYTES / 32;
        for (const Word &w : inputs)
            *w.at = start[w.symbol] + w.offset;
        const u32 dense = base + arena->dense / 32, *v = constant.empty() && matrix.empty() ? nullptr : values + size_t(row.at(step)) * (constant.size() + 16 * matrix.size());
        for (u32 *w : constant)
            *w = dense + *v++;
        for (u32 *body : matrix) {
            for (u32 k = 0; k < 9; ++k)
                body[Loads::STREAM + k] = dense + *v++;
            std::memcpy(body + Loads::TABLE, v, 24), v += 6;
            body[Loads::DECODER] = (body[Loads::DECODER] & 0xFFFF) | *v++;
        }
    }
    // Let a slot read an expert, as three parts with offsets in the experts' buffer, whose scales begin at `scale` bytes in it.
    // `bank` is 0 for the first buffer, and otherwise tells which of the further ones it is.
    void seat(u32 slot, const Loads::Part *parts, size_t scale, u32 bank) {
        const u32 from = bank ? here->more[bank - 1] : here->experts;
        for (u32 j = 0; j < 3; ++j) {
            u32 *body = expert[3 * slot + j];
            for (u32 k = 0; k < 9; ++k)
                body[Loads::STREAM + k] = from + parts[j].stream[k];
            std::memcpy(body + Loads::TABLE, parts[j].table, sizeof parts[j].table);
            body[Loads::DECODER] = (body[Loads::DECODER] & 0xFFFF) | parts[j].escape;
        }
        for (const Word &w : scales[slot])
            *w.at = from + u32(scale / 32) + w.offset;
    }
    // Send the list and run.
    double run() {
        for (const char *line : lines)
            flush(line, 1);
        settle();
        TRY(NeuronExecution_setBoostHint(host->session->go, ++host->serial & 1 ? 99 : 100));
        const double start = now();
        ran[ran_at++ % ran.size()] = {this, step};
        if (const int rc = NeuronExecution_compute(host->session->go)) {
            std::printf("FAIL %s in the lists of %s: error %d after %.1f ms, run %d of these lists\n", name.c_str(), host->name.c_str(), rc, (now() - start) / 1e3, host->serial);
            if (failed)
                failed(*this);
            _exit(1);
        }
        const double t = now() - start;
        return took += t, ++runs, t;
    }
    static constexpr size_t TAP_BYTES = 32768;
    static inline std::array<std::pair<const Shared *, u32>, 8> ran{}; // The last runs, with their steps.
    static inline u32 ran_at = 0;
    u32 step = 0;
    static inline std::function<void(Shared &)> failed; // Says more about a run that the chip gave up.

  private:
    struct Word {
        u32 *at, symbol, offset;
    };
    // Bind a buffer for one run, and return the address / 32 at which the host sees it from then on.
    u32 show(const Buffer *b) {
        TRY(NeuronExecution_setInputFromMemory(host->session->go, 0, nullptr, b->memory, 0, host->session->entries[0].bound)); // The residual.
        host->session->compute(); // Only then the addresses are in the list.
        u32 at = 0;
        for (const Word &w : inputs)
            if (w.symbol == (host->kind == "looks" ? R_MID : R_IN)) // That one begins with what `asks` left.
                at = *w.at - w.offset;
        if (!at)
            std::printf("FAIL %s: no address for a buffer\n", name.c_str()), _exit(1);
        return at;
    }
    static size_t in_pages(u32 lines) { return (32 * size_t(lines) + 4095) / 4096 * 4096; }
    static bool is_load(const u32 *body) { return body[-1] >> 24 == 0xA5 && (body[-1] & 0xFFF) == Loads::LOAD; }

    // Load the network, which then is a host. The driver may give the lists in another order than on the day of the map.
    // Their loads tell them apart.
    void loaded(u32 count, const u32 *sizes, const std::vector<std::pair<const u32 *, u32>> &loads, const u32 *entry, u32 into, std::vector<std::shared_ptr<Host>> &hosts,
                std::vector<u32 *> &list, std::vector<const u32 *> &copy) {
        host = std::make_shared<Host>(), host->name = name, host->kind = name.substr(0, name.find('.')), hosting = true;
        std::map<std::string, Buffer *> all;
        std::map<std::string, size_t> begins = common.at;
        for (const auto &[key, at] : common.at)
            all[key] = common.buffer;
        for (const auto &[key, at] : common.aside_at)
            all[key] = common.aside, begins[key] = at;
        host->session = Session::of(name + ".net"), host->session->bind((name + ".plan").c_str(), std::move(all), begins);
        host->session->compute();
        std::vector<std::pair<u32 *, size_t>> mine;
        for (int f : host->session->lists)
            if (const size_t bytes = lseek(f, 0, SEEK_END); bytes)
                if (void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0); p != MAP_FAILED)
                    mine.push_back({static_cast<u32 *>(p), bytes / 4});
        if (std::getenv("MIXED")) // For a test.
            std::shuffle(mine.begin(), mine.end(), std::mt19937(std::random_device{}()));
        // Lists of one size come in no certain order, and one start in ten took two for each other. In the right one, all addresses
        // of our buffers lead to the same start. Begin with the list that has most of them.
        std::vector<u32> order(count), addresses(count);
        for (u32 i = 0; i < into; ++i)
            ++addresses[entry[4 * i]];
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return addresses[a] > addresses[b]; });
        std::map<bool, u32> starts; // Of the common buffer and of the one aside.
        for (u32 l : order)
            for (auto &[p, n] : mine) {
                bool fits = p && n == sizes[l];
                u32 seen = 0;
                for (const auto &[from, many] : loads)
                    for (u32 i = 0; i < many && fits; ++i)
                        if (from[2 * i] == l)
                            fits = is_load(p + from[2 * i + 1]), ++seen;
                auto found = starts;
                for (const u32 *e = entry; e < entry + 4 * into && fits; e += 4)
                    if (e[0] == l) {
                        const auto away = common.aside_at.find(NAMES[e[2]]);
                        const bool apart = away != common.aside_at.end();
                        const u32 start = p[e[1]] - e[3] - u32((apart ? away->second : common.at.at(NAMES[e[2]])) / 32);
                        fits = found.emplace(apart, start).first->second == start;
                    }
                if (fits && (seen || count == mine.size())) {
                    copy[l] = list[l] = p, p = nullptr, starts = found;
                    break;
                }
            }
        for (u32 l = 0; l < count; ++l)
            if (const size_t used = list[l] ? length_of(list[l], sizes[l]) : 0)
                host->lists.push_back({list[l], sizes[l], used, used});
        std::sort(host->lists.begin(), host->lists.end(), [](const auto &a, const auto &b) { return a.longest > b.longest; });
        for (const Host::List &l : host->lists)
            image.push_back({common.take(l.longest), l.longest}), std::memcpy(image.back().first, l.words, l.longest * 4);
        host->holds = this, hosts.push_back(host);
    }
    // Find a host, and turn the program's addresses into those that the host sees. See `program` in steps.py for the file.
    void carried(const std::vector<u32> &file, u32 count, const std::vector<std::shared_ptr<Host>> &hosts, std::vector<u32 *> &list, std::vector<const u32 *> &copy) {
        const u32 owns = file[1], spills = file[2], *used = &file[5], *moves = used + count, *from = moves + 3 * (owns + spills);
        const bool for_prompts = name.find('.') == name.npos; // Then `hosts` has the one that is meant.
        std::vector<u32> order;
        size_t words = 0;
        for (u32 l = 0; l < count; words += used[l++])
            if (used[l])
                order.push_back(l);
        std::sort(order.begin(), order.end(), [&](u32 a, u32 b) { return used[a] > used[b]; });
        for (const auto &h : hosts) {
            bool fits = (for_prompts || h->kind == name.substr(0, name.find('.'))) && h->lists.size() == order.size();
            for (size_t i = 0; i < order.size() && fits; ++i)
                fits = used[order[i]] <= h->lists[i].longest;
            if (fits && (!host || h->lists[0].longest < host->lists[0].longest))
                host = h;
        }
        if (file[0] != count || !host || file.size() != size_t(from - file.data()) + words + 8 * size_t(file[4]) || common.at.at("scratch") + 32 * size_t(file[3]) > common.at.at("numbers"))
            std::printf("FAIL %s: no loaded network can run its program\n", name.c_str()), _exit(1);
        std::vector<u32 *> mine(count);
        for (u32 l = 0; l < count; from += used[l++])
            copy[l] = mine[l] = common.take(used[l]), std::memcpy(mine[l], from, used[l] * 4);
        // Its own constants lie behind those of the others.
        static size_t numbers_used = 0;
        const size_t numbers = common.at.at("numbers") + numbers_used;
        numbers_used += in_pages(file[4]);
        std::memcpy(common.held + numbers, from, 32 * size_t(file[4])), clean(common.held + numbers, 32 * size_t(file[4]));
        for (u32 i = 0; i < owns + spills; ++i, moves += 3)
            mine[moves[0]][moves[1]] = host->sees_common + moves[2] + u32((i < owns ? numbers : common.at.at("scratch")) / 32);
        for (size_t i = 0; i < order.size(); ++i)
            list[order[i]] = host->lists[i].words, image.push_back({mine[order[i]], used[order[i]]});
    }
    // Bring its program into the lists of the host, unless it is there.
    void install() {
        if (host->holds == this)
            return;
        for (size_t i = 0; i < image.size(); ++i) {
            const auto [from, size] = image[i];
            Host::List &to = host->lists[i];
            std::memcpy(to.words, from, size * 4);
            if (to.filled > size)
                std::memset(to.words + size, 0, (to.filled - size) * 4);
            flush(to.words, std::max(to.filled, size) * 4), to.filled = size;
        }
        host->holds = this;
    }

    Common &common;
    u32 copy_of_rows;
    std::shared_ptr<Host> host;
    bool hosting = false;
    std::vector<std::pair<u32 *, size_t>> image; // Its program, in the order of the host's lists.
    std::vector<u32> map;
    const u32 *values = nullptr;
    std::vector<u32 *> expert, matrix, constant;
    std::vector<Word> inputs;
    std::vector<std::vector<Word>> scales;
    std::vector<const char *> lines; // The cache lines of all words that change.
    std::map<u32, u32> row;
    const Host::Seen *here = nullptr; // What the host sees of the step that comes next.
};
