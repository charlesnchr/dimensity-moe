// serve.h with a machine that only pretends: its next word depends on every token that it has read, in their order, and on
// caches ordered by place that get written over like the real ones. So a wrong copy or a missed token changes its words.
#include "../serve.h"
#include "../keeper.h"
#include <map>
#include <memory>
#include <unistd.h>

struct Pretend {
    using u32 = uint32_t;
    std::vector<int> all;
    std::vector<uint64_t> cache = std::vector<uint64_t>(1 << 16); // of each place
    uint64_t state = 7;
    u32 done = 0, reads = 0, longest = 0, wait = 0; // The last: microseconds a pass.
    struct Copy {
        uint64_t state;
        u32 done;
    } copies[8];
    u32 at() const { return done; }
    const std::vector<int> &text() const { return all; }
    void forget() { state = 7, done = 0, all.clear(); }
    void save(u32 c) { copies[c] = {state, done}; }
    void back(u32 c) { state = copies[c].state, done = copies[c].done, all.resize(done); }
    void take(int id) { state = (state ^ uint64_t(id)) * 0x9E3779B97F4A7C15ull, state ^= state >> 29, cache[done] = state * 31 + id, ++done, ++reads; }
    int next() const {
        uint64_t sum = state;
        for (u32 i = 0; i < done; ++i)
            sum = sum * 1099511628211ull + cache[i];
        return sum % 97 ? int(sum % 1000) : 248046;
    }
    int read(const std::vector<int> &ids, const std::function<void(u32)> &told) {
        all = ids, longest = std::max<u32>(longest, ids.size() - done);
        while (done < all.size())
            take(all[done]);
        told(done);
        const int w = next();
        all.push_back(w);
        return w;
    }
    std::vector<int> go() { // One to four words a pass.
        std::vector<int> some;
        if (wait)
            ::usleep(wait);
        for (u32 n = 1 + done % 4; n; --n) {
            take(all[done]);
            some.push_back(next()), all.push_back(some.back());
        }
        return some;
    }
    void busy(bool) {}
    std::string notes; // Where it writes how much room it was told to leave.
    void like(const Taste &t) {
        if (FILE *f = notes.empty() ? nullptr : std::fopen((notes + ".taste").c_str(), "w"))
            std::fprintf(f, "%g %g %u", t.heat, t.share, t.few), std::fclose(f);
    }
    void leave_room(u32 mib) {
        if (FILE *f = std::fopen(notes.c_str(), "w"))
            std::fprintf(f, "%u", mib), std::fclose(f);
    }
    bool store(FILE *f, const std::vector<u32> &some) const {
        const u32 n = all.size();
        bool good = std::fwrite(&n, 4, 1, f) && std::fwrite(&done, 4, 1, f) && std::fwrite(&state, 8, 1, f) && std::fwrite(all.data(), 4, n, f) == n && std::fwrite(cache.data(), 8, done, f) == done;
        for (u32 c : some)
            good = good && std::fwrite(&copies[c], sizeof(Copy), 1, f);
        return good;
    }
    bool load(FILE *f, const std::vector<u32> &some) {
        u32 n = 0;
        bool good = std::fread(&n, 4, 1, f) && std::fread(&done, 4, 1, f) && std::fread(&state, 8, 1, f);
        all.resize(good ? n : 0), good = good && std::fread(all.data(), 4, n, f) == n && std::fread(cache.data(), 8, done, f) == done;
        for (u32 c : some)
            good = good && std::fread(&copies[c], sizeof(Copy), 1, f);
        return good;
    }
};

// With a `shelf`, the machine is put away now and then, and another one goes on from there. It also holds the chats that wait,
// at most `room` bytes of them, and `spoil` breaks one of the files now and then.
extern "C" int chats(unsigned seed, int rounds, unsigned *read, unsigned *asked, const char *shelf, unsigned long room, int spoil, int most) {
    auto now = std::make_unique<Pretend>();
    std::unique_ptr<Serve<Pretend>> serves;
    const auto begin = [&] { serves = std::make_unique<Serve<Pretend>>(*now, "pretend", "", 60000), serves->shelf = shelf, serves->worth = 60, serves->gain = 30, serves->room = room; };
    begin();
    std::srand(seed);
    const std::vector<int> system = [] { std::vector<int> v; for (int i = 0; i < 300; ++i) v.push_back(std::rand() % 1000); return v; }();
    std::vector<std::vector<int>> chats;
    int wrong = 0;
    for (int r = 0; r < rounds; ++r) {
        if (chats.empty() || (std::rand() % 6 == 0 && int(chats.size()) < most))
            chats.push_back(system);
        auto &c = std::rand() % 4 ? chats.back() : chats[std::rand() % chats.size()];
        if (std::rand() % 9 == 0 && c.size() > 320) // The user takes something back.
            c.resize(300 + std::rand() % (c.size() - 300));
        for (int n = 1 + std::rand() % 40; n; --n)
            c.push_back(std::rand() % 1000);
        if (*shelf && std::rand() % 7 == 0) {
            wrong += !serves->store();
            serves.reset(), now = std::make_unique<Pretend>(), begin(), wrong += !serves->load();
        }
        if (spoil && std::rand() % 5 == 0 && !serves->kept.empty()) {
            const auto &one = serves->kept[std::rand() % serves->kept.size()];
            wrong += ::truncate(serves->file_of(one.number).c_str(), std::rand() % one.bytes);
        }
        const unsigned before = now->reads;
        const auto words = serves->answer(c, 1 + std::rand() % 60, 300, [](const std::string &) {});
        *asked += c.size() + words.size(), *read += now->reads - before;
        Pretend fresh; // Read from the start.
        Serve<Pretend> t{fresh, "pretend", "", 60000};
        wrong += t.answer(c, words.size(), 0, [](const std::string &) {}) != words;
        c.insert(c.end(), words.begin(), words.end());
        size_t bytes = 0;
        for (const auto &k : serves->kept)
            bytes += k.bytes;
        wrong += serves->kept.size() > serves->FILES || (bytes > room && serves->kept.size() > 1);
        if (std::rand() % 5 == 0) // It was stopped, and the app shows less than it wrote.
            c.resize(c.size() - std::rand() % words.size());
    }
    return wrong;
}
// How many chats lie there.
extern "C" int shelf(const char *path) {
    Pretend a;
    Serve<Pretend> s{a, "pretend", "", 60000};
    return s.shelf = path, s.look_at_shelf(), s.kept.size();
}
extern "C" int serve(int port, const char *secret, int answers) {
    // Never destroyed, because at the end of the program that would wait for the thread that waits for questions.
    static Pretend &a = *new Pretend;
    static Serve<Pretend> &s = *new Serve<Pretend>{a, "pretend", secret, 60000};
    return s.run(port, answers);
}
#ifdef PROGRAM
// serve PORT IDLE SHELF START      an engine that takes START seconds to start
// keep PORT IDLE SHELF START       a keeper of such engines, which listen on the next port
int main(int, char **argv) {
    const int port = std::atoi(argv[2]);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argv[1] == std::string("keep"))
        return Keeper{"{\"model\": \"pretend\", \"context\": 60000}", "secret", port, port + 1, [&] {
                          const pid_t p = ::fork();
                          if (!p)
                              ::execl("/proc/self/exe", argv[0], "serve", std::to_string(port + 1).c_str(), argv[3], argv[4], argv[5], nullptr), ::_exit(127);
                          return p;
                      }}.run();
    static Pretend a;
    static Serve<Pretend> s{a, "pretend", "secret", 60000};
    ::usleep(std::atof(argv[5]) * 1e6);
    a.wait = 30000, s.idle = std::atof(argv[3]), s.shelf = argv[4], s.soon = 0.3, a.notes = s.shelf + ".room", s.load();
    s.short_of_memory = [&] { return !::access((s.shelf + ".short").c_str(), F_OK); };
    s.run(port), std::fflush(stdout), ::_exit(0);
}
#endif
// The rule for the token after `n` others, and whether they repeat themselves.
extern "C" int next(const int *ids, int n, int wanted) { return Form::next({ids, ids + n}, n, wanted); }
extern "C" int copied(const int *ids, int n, int most, int *out) {
    const auto some = Form::copied({ids, ids + n}, most);
    std::copy(some.begin(), some.end(), out);
    return some.size();
}
extern "C" int repeats(const int *ids, int n) { return Form::repeats({ids, ids + n}); }
// The chances of `n` words with these scores, by `how` ("t=1 p=0.95"). Returns how many stay.
extern "C" int chances(const float *score, int n, const char *how, int *ids, float *p) {
    Taste taste;
    std::string all = how;
    for (size_t cut; !all.empty(); all.erase(0, cut == all.npos ? cut : cut + 1))
        cut = all.find(' '), taste.take(all.substr(0, cut));
    Chances some;
    for (int i = 0; i < n; ++i)
        some.push_back({i, score[i]});
    to_chances(some, taste);
    for (size_t i = 0; i < some.size(); ++i)
        ids[i] = some[i].id, p[i] = some[i].p;
    return some.size();
}
// Let a drafter with the chances `its` write ahead of a model with the chances `mine`, [word before][word] both, and count which
// three words come first. The first word before them is 0. A pass guesses up to three words, the drafter's best ones, and fewer if
// it is not sure. With `eager` a guess also passes when the model only finds it likely, which is wrong. Returns how many passed.
extern "C" long ahead(const float *mine, const float *its, int n, long rounds, unsigned seed, int eager, long *count) {
    Dice dice{std::mt19937_64(seed)};
    long passed = 0;
    for (long r = 0; r < rounds; ++r) {
        std::vector<int> text{0};
        while (text.size() < 4) {
            std::vector<int> guess;
            for (int before = text.back(); guess.size() < 3; before = guess.back()) {
                const float *row = its + before * n, *best = std::max_element(row, row + n);
                if (*best < 0.4f)
                    break;
                guess.push_back(best - row);
            }
            for (size_t t = 0;; ++t) {
                Chances model;
                for (int i = 0; i < n; ++i)
                    if (const float p = mine[text.back() * n + i]; p > 0)
                        model.push_back({i, p});
                const bool likes = eager && t < guess.size() && mine[text.back() * n + guess[t]] > 0.3f;
                text.push_back(likes ? guess[t] : dice.draw(model));
                if (t == guess.size() || text.back() != guess[t])
                    break;
                ++passed;
            }
        }
        ++count[(text[1] * n + text[2]) * n + text[3]];
    }
    return passed;
}
