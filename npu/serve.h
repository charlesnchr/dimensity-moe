// The engine as a program that stays, for an app on the same phone. It listens on 127.0.0.1 and speaks lines of text:
//
//   > PENKNIFE1 secret                    < HELLO {"model": ..., "context": ...}
//   > GEN most shared id id id ...     < READ done total | WORDS id id ... | DONE stop|length|loop|stopped {...} | FAIL why
//     How the words are drawn may stand before the numbers: t=1 p=0.95 k=20, see taste.h. Otherwise always the best one is taken.
//   > STOP
//   > WAKE                                somebody is about to ask
//   > REST seconds                        nobody will for now, so leave after so long, unless somebody does ask or says otherwise
//   > ROOM mib                            leave this much of the phone's memory to other apps from now on
//
// A chat grows at its end, so the next question is mostly the same text with a little more. What has been read stays. The model
// has layers whose state cannot go back, therefore copies of the state are kept at places worth going back to: behind the
// first `shared` tokens, which are the same in every chat, and behind the last questions. The caches of the other layers are
// ordered by place and need no copies, as long as nothing else was written over them.
//
// It holds one chat. The others lie in files, which hold 20 KB for each token, and to read a chat from there takes a tenth of
// the time that the model needs to read its text. So before a chat makes room for another one, it is put away, and each
// question goes to the one that knows most of its text already.
#pragma once
#include "form.h"
#include "taste.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

// Machine: u32 at()                          how many tokens it has read
//          const std::vector<int> &text()    the text, of which the first at() tokens are read
//          void forget()                     start a new text
//          void save(u32 copy), back(u32 copy)
//          int read(ids, told)               read `ids` from at() to the end and return the word that follows
//          std::vector<int> go()             the next words. All but the last are read then
//          void busy(bool)
//          void like(const Taste &)          how the next answer's words are drawn
//          void leave_room(u32 mib)          of memory to others. Called by other threads, at any time
//          bool store(FILE *, const std::vector<u32> &copies), load(...)   write and read all of it, with these copies
template <class Machine> struct Serve {
    using u32 = uint32_t;
    static constexpr u32 COPIES = 3, SHARED = 0; // The first copy is that behind the shared tokens. Each takes 31 MB.
    static constexpr u32 LOT = 128;                // Long texts are read in lots, which start at a multiple of this.
    static constexpr int END = 248046, EOS = 248044;
    struct Mark {
        u32 at = 0, used = 0; // 0 is a free copy.
    };
    Machine &m;
    std::string model, secret;
    u32 context;
    Mark marks[COPIES] = {};
    u32 turn = 0;
    std::atomic<bool> stopped{false};
    // After `idle` seconds without a question the machine's memory goes back to the phone. What it knows is kept in a file, so
    // that a long chat need not be read again. It is also kept when many new tokens have been read and it is quiet.
    double idle = 0;
    // The same after `soon` seconds when the last app has gone, and at once when `short_of_memory` says so. Then Android has
    // begun to close what the user looks at.
    double soon = 20;
    std::function<bool()> short_of_memory{};
    static constexpr u32 MUCH = 4000, QUIET = 20;
    u32 unkept = 0; // Tokens since then.

    // The chats that were put away, in files that begin with `shelf`.
    struct Kept {
        u32 number = 0;
        int64_t when = 0;
        size_t bytes = 0;
        Mark marks[COPIES] = {};
        std::vector<int> ids{};
    };
    std::string shelf{};
    std::vector<Kept> kept{};
    int mine = -1;                   // The file of the chat that the machine holds, or -1 if it has none yet.
    u32 worth = 1000, gain = 500;    // A chat is put away if that saves so many tokens, and taken out if that does.
    size_t room = size_t(3) << 30;   // Bytes for all of them.
    static constexpr u32 FILES = 12, SIGN = 0x504B0002;
    static constexpr int64_t DAYS = 14 * 24 * 3600; // A thread that was deleted in the app is forgotten here after that.

    struct Head {
        u32 sign, count;
        int64_t when;
        Mark marks[COPIES];
        u32 turn;
    };
    std::string file_of(u32 number) const { return shelf + "." + std::to_string(number); }
    void drop(size_t i) { std::remove(file_of(kept[i].number).c_str()), kept.erase(kept.begin() + i); }
    size_t oldest() const {
        return std::min_element(kept.begin(), kept.end(), [&](const Kept &a, const Kept &b) { return std::pair(int(a.number) == mine, a.when) < std::pair(int(b.number) == mine, b.when); }) - kept.begin();
    }
    std::vector<u32> used_copies() const {
        std::vector<u32> some;
        for (u32 k = 0; k < COPIES; ++k)
            if (marks[k].at)
                some.push_back(k);
        return some;
    }
    // See which chats lie there.
    void look_at_shelf() {
        kept.clear();
        if (!shelf.empty())
            std::remove(shelf.c_str()); // From the time when there was one file.
        for (u32 n = 0; n < FILES && !shelf.empty(); ++n) {
            FILE *f = std::fopen(file_of(n).c_str(), "rb");
            if (!f)
                continue;
            Head h{};
            struct stat is{};
            Kept one;
            bool good = std::fread(&h, sizeof h, 1, f) == 1 && h.sign == SIGN && h.count && h.count < 1u << 20 && std::time(nullptr) - h.when < DAYS && !::fstat(::fileno(f), &is);
            if (good)
                one.number = n, one.when = h.when, one.bytes = is.st_size, one.ids.resize(h.count), std::copy(h.marks, h.marks + COPIES, one.marks), good = std::fread(one.ids.data(), sizeof(int), h.count, f) == h.count;
            std::fclose(f);
            if (good)
                kept.push_back(std::move(one));
            else
                std::remove(file_of(n).c_str());
        }
    }
    // Put the chat away.
    bool store() {
        if (shelf.empty() || !m.at())
            return false;
        const auto at_mine = [&] { return std::find_if(kept.begin(), kept.end(), [&](const Kept &k) { return int(k.number) == mine; }); };
        if (mine < 0) {
            if (kept.size() == FILES)
                drop(oldest());
            for (mine = 0; at_mine() != kept.end();)
                ++mine;
        }
        const std::string name = file_of(mine), fresh = shelf + ".new";
        FILE *f = std::fopen(fresh.c_str(), "wb");
        if (!f)
            return false;
        std::setvbuf(f, nullptr, _IONBF, 0);
        Kept one;
        one.number = mine, one.when = std::time(nullptr), one.ids.assign(m.text().begin(), m.text().begin() + m.at()), std::copy(marks, marks + COPIES, one.marks);
        for (const Kept &k : kept)
            one.when = std::max(one.when, k.when + 1); // The last one is the first to come back.
        Head h{SIGN, m.at(), one.when, {}, turn};
        std::copy(marks, marks + COPIES, h.marks);
        bool good = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(one.ids.data(), sizeof(int), one.ids.size(), f) == one.ids.size() && m.store(f, used_copies());
        struct stat is{};
        good = !::fstat(::fileno(f), &is) && good;
        good = !std::fclose(f) && good && !std::rename(fresh.c_str(), name.c_str());
        if (!good)
            return std::remove(fresh.c_str()), false;
        one.bytes = is.st_size;
        if (const auto old = at_mine(); old != kept.end())
            kept.erase(old);
        kept.push_back(std::move(one));
        const auto all = [&] { size_t sum = 0; for (const Kept &k : kept) sum += k.bytes; return sum; };
        while (kept.size() > 1 && all() > room)
            drop(oldest());
        return unkept = 0, true;
    }
    // Take out the last one, or the `i`-th.
    bool load() { return look_at_shelf(), !kept.empty() && load(std::max_element(kept.begin(), kept.end(), [](const Kept &a, const Kept &b) { return a.when < b.when; }) - kept.begin()); }
    bool load(size_t i) {
        const Kept &one = kept[i];
        FILE *f = std::fopen(file_of(one.number).c_str(), "rb");
        Head h{};
        std::copy(one.marks, one.marks + COPIES, marks);
        bool good = f != nullptr;
        if (good) {
            std::setvbuf(f, nullptr, _IONBF, 0);
            good = std::fread(&h, sizeof h, 1, f) == 1 && !std::fseek(f, long(one.ids.size() * sizeof(int)), SEEK_CUR) && m.load(f, used_copies()) && m.at() == one.ids.size() && m.text().size() >= one.ids.size() &&
                   std::equal(one.ids.begin(), one.ids.end(), m.text().begin());
            std::fclose(f);
        }
        if (good)
            return turn = h.turn, mine = one.number, unkept = 0, true;
        m.forget(), turn = 0, mine = -1, drop(i);
        for (Mark &k : marks)
            k = {};
        return false;
    }
    // How many tokens of `ids` a chat with this text and these copies need not read again.
    static u32 saved(const std::vector<int> &ids, const std::vector<int> &text, u32 at, const Mark *marks) {
        const u32 most = std::min<size_t>({at, ids.size(), text.size()}), same = std::mismatch(ids.begin(), ids.begin() + most, text.begin()).first - ids.begin();
        if (same == at && same < ids.size())
            return same;
        u32 best = 0;
        for (u32 k = 0; k < COPIES; ++k)
            if (marks[k].at <= same && marks[k].at < ids.size())
                best = std::max(best, marks[k].at);
        return best;
    }
    // Change to the chat that knows most of `ids`, and keep this one if much of it would be lost.
    void change_to(const std::vector<int> &ids) {
        if (shelf.empty())
            return;
        const u32 here = saved(ids, m.text(), m.at(), marks);
        u32 most = 0, number = 0;
        Kept *best = nullptr;
        for (Kept &k : kept)
            if (const u32 there = saved(ids, k.ids, k.ids.size(), k.marks); int(k.number) != mine && there > most)
                most = there, number = k.number, best = &k;
        const bool changes = most >= here + gain;
        if (changes)
            best->when = std::max<int64_t>(best->when, std::time(nullptr)); // Or it might have to go to make room for this one.
        if (const u32 lost = m.at() - (changes ? 0 : here); lost >= worth) {
            const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
            const double start = now();
            if (unkept && store())
                std::printf("put a chat of %u tokens away in %.2f s\n", m.at(), now() - start);
            mine = -1; // What follows gets a file of its own.
        }
        if (changes)
            for (size_t i = 0; i < kept.size(); ++i) // `store` may have moved it.
                if (kept[i].number == number) {
                    const bool good = load(i);
                    std::printf("%s a chat of %u tokens\n", good ? "took out" : "could not read", m.at());
                    break;
                }
    }

    // Bring the machine to the longest part of `ids` that it still knows, and leave at least one token to read. Returns how many
    // tokens need not be read again.
    u32 return_to(const std::vector<int> &ids) {
        const auto &text = m.text();
        u32 same = 0;
        const u32 known = std::min<size_t>(m.at(), ids.size());
        while (same < known && text[same] == ids[same])
            ++same;
        for (Mark &k : marks) // What is behind the same part gets written over now.
            if (k.at > same)
                k = {};
        if (same == m.at() && same < ids.size())
            return same;
        Mark *best = nullptr;
        for (Mark &k : marks)
            if (k.at && k.at < ids.size() && (!best || k.at > best->at))
                best = &k;
        if (!best)
            return m.forget(), 0;
        best->used = ++turn;
        m.back(best - marks);
        return best->at;
    }
    void mark(u32 copy) { m.save(copy), marks[copy] = {m.at(), ++turn}; }
    void mark_question() {
        u32 oldest = SHARED + 1;
        for (u32 k = SHARED + 1; k < COPIES; ++k) {
            if (marks[k].at == m.at())
                return;
            if (marks[k].used < marks[oldest].used)
                oldest = k;
        }
        mark(oldest);
    }

    // Answer. `say` gets the lines. Returns the words, for tests.
    std::vector<int> answer(const std::vector<int> &ids, u32 most, u32 shared, const std::function<void(const std::string &)> &say) {
        const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const double start = now();
        std::vector<int> words;
        if (ids.empty() || ids.size() + 16 > context) {
            say("FAIL the text has " + std::to_string(ids.size()) + " tokens and there is room for " + std::to_string(context));
            return words;
        }
        most = std::min<size_t>(most, context - ids.size() - 8);
        m.busy(true), change_to(ids);
        const u32 kept = return_to(ids), total = ids.size();
        const auto told = [&](u32 done) { say("READ " + std::to_string(done) + " " + std::to_string(total)); };
        told(kept);
        int next = 0;
        shared -= shared % LOT;
        if (shared > kept && shared < total) {
            m.read({ids.begin(), ids.begin() + shared}, told);
            mark(SHARED);
        }
        if (!stopped) {
            next = m.read(ids, told);
            mark_question();
        }
        const double middle = now();
        const char *reason = "stopped";
        for (std::vector<int> some{next}; !stopped; some = m.go()) {
            std::string line = "WORDS";
            bool over = false;
            for (int id : some) {
                words.push_back(id), line += " " + std::to_string(id);
                if ((over = id == END || id == EOS)) {
                    reason = "stop";
                    break;
                }
                if ((over = words.size() >= most)) {
                    reason = "length";
                    break;
                }
            }
            say(line);
            if (over)
                break;
            if (words.size() / 64 != (words.size() - some.size()) / 64 && Form::repeats(words)) {
                reason = "loop"; // It would go on until the text is full.
                break;
            }
        }
        m.busy(false), unkept += total - kept + words.size();
        char stats[200];
        std::snprintf(stats, sizeof stats, "{\"kept\": %u, \"read\": %u, \"read_ms\": %.0f, \"words\": %zu, \"words_ms\": %.0f}", kept, total - kept, middle - start, words.size(), now() - middle);
        say(std::string("DONE ") + reason + " " + stats);
        return words;
    }

    // Lines from the app, which come while an answer goes out too. Several programs may be connected, and they take turns: when
    // only the last one was served, two of them threw each other out every three seconds.
    std::map<int, int> connected{}; // The socket of each. The system gives a socket's number to the next one, so they have their own.
    int numbers = 0;
    int answers_to = -1; // Whose question is being answered.
    std::mutex lock{}, writing{};
    std::condition_variable some{};
    bool woken = false; // Somebody is about to ask.
    double rests = -1;  // Nobody is, for so many seconds.
    bool news = false;  // Something else to look at.
    std::deque<std::pair<int, std::string>> asked{}; // Each with the connection that it came from.

    void send(int to, const std::string &line) {
        std::lock_guard<std::mutex> g(writing);
        const auto one = connected.find(to);
        if (one == connected.end())
            return;
        const std::string all = line + "\n";
        for (size_t at = 0; at < all.size();) {
            const ssize_t n = ::send(one->second, all.data() + at, all.size() - at, MSG_NOSIGNAL);
            if (n <= 0) {
                if (to == answers_to)
                    stopped = true;
                return;
            }
            at += n;
        }
    }
    void listen_to(int line_in) {
        int from = 0;
        std::string rest;
        bool known = false;
        std::vector<char> part(1 << 16);
        for (ssize_t n; (n = ::recv(line_in, part.data(), part.size(), 0)) > 0;) {
            rest.append(part.data(), n);
            for (size_t cut; (cut = rest.find('\n')) != rest.npos; rest.erase(0, cut + 1)) {
                const std::string line = rest.substr(0, cut);
                if (!known) {
                    if (line != "PENKNIFE1 " + secret && !(secret.empty() && line.rfind("PENKNIFE1", 0) == 0)) {
                        ::close(line_in);
                        return;
                    }
                    known = true;
                    {
                        std::lock_guard<std::mutex> g(writing);
                        connected[from = ++numbers] = line_in;
                    }
                    send(from, "HELLO {\"model\": \"" + model + "\", \"context\": " + std::to_string(context) + "}");
                } else if (line == "STOP") {
                    give_up(from);
                } else if (line == "WAKE") {
                    std::lock_guard<std::mutex> g(lock);
                    woken = true, rests = -1, some.notify_one();
                } else if (line.rfind("ROOM", 0) == 0) {
                    m.leave_room(std::max(0, std::atoi(line.c_str() + 4)));
                    std::lock_guard<std::mutex> g(lock);
                    news = true, some.notify_one();
                } else if (line.rfind("REST", 0) == 0) {
                    std::lock_guard<std::mutex> g(lock);
                    rests = std::max(0., std::atof(line.c_str() + 4)), woken = false, some.notify_one();
                } else {
                    std::lock_guard<std::mutex> g(lock);
                    asked.push_back({from, line}), some.notify_one();
                }
            }
            if (rest.size() > (4u << 20))
                break;
        }
        give_up(from);
        bool last;
        {
            std::lock_guard<std::mutex> g(writing);
            last = connected.erase(from) && connected.empty();
        }
        if (last) {
            std::lock_guard<std::mutex> g(lock);
            rests = soon, some.notify_one();
        }
        ::close(line_in);
    }
    // Forget what this one asked, and stop its answer.
    void give_up(int from) {
        std::lock_guard<std::mutex> g(lock), h(writing);
        std::erase_if(asked, [&](const auto &a) { return a.first == from; });
        if (answers_to == from)
            stopped = true;
    }
    // Wait for a question. Returns false when it is time to leave.
    bool asked_in_time(std::unique_lock<std::mutex> &g) {
        using Clock = std::chrono::steady_clock;
        auto since = Clock::now();
        const auto past = [&] { return std::chrono::duration<double>(Clock::now() - since).count(); };
        double patience = idle;
        bool kept = false;
        for (; asked.empty();) {
            news = false;
            if (woken)
                woken = false, since = Clock::now(), patience = idle, kept = false;
            if (rests >= 0)
                patience = past() + std::min(rests, idle), rests = -1;
            const double quiet = idle ? std::min<double>(QUIET, idle / 2) : QUIET;
            if (!kept && past() >= quiet) {
                kept = true;
                if (unkept >= MUCH && !shelf.empty()) {
                    g.unlock(), store(), g.lock();
                    continue;
                }
            }
            if (idle && past() >= patience)
                return false;
            if (idle && short_of_memory) {
                g.unlock();
                const bool now = short_of_memory();
                g.lock();
                if (now && asked.empty() && !woken)
                    return std::printf("leaves early, because memory is short\n"), false;
            }
            const double next = std::min(kept ? 1e9 : quiet, idle ? patience : 1e9) - past();
            some.wait_for(g, std::chrono::duration<double>(std::clamp(next, 0.001, idle && short_of_memory ? 0.25 : 3600.)), [&] { return !asked.empty() || woken || rests >= 0 || news; });
        }
        return true;
    }
    // Serve for good, or until nobody has asked for `idle` seconds. Returns false when the port cannot be had.
    bool run(int port, u32 answers = ~0u) {
        const int door = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), yes = 1;
        ::setsockopt(door, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        sockaddr_in here{};
        here.sin_family = AF_INET, here.sin_port = htons(port), here.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::bind(door, reinterpret_cast<sockaddr *>(&here), sizeof here) || ::listen(door, 4))
            return std::printf("FAIL port %d: %s\n", port, std::strerror(errno)), false;
        std::printf("serving on port %d\n", port);
        std::thread([this, door] {
            for (int one; (one = ::accept4(door, nullptr, nullptr, SOCK_CLOEXEC)) >= 0;) {
                const int yes = 1;
                ::setsockopt(one, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof yes);
                const timeval patience{5, 0}; // Nobody else is answered while one does not take its lines.
                ::setsockopt(one, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof patience);
                std::thread([this, one] { listen_to(one); }).detach();
            }
        }).detach();
        for (; answers; --answers) {
            std::pair<int, std::string> next;
            {
                std::unique_lock<std::mutex> g(lock);
                if (!asked_in_time(g)) {
                    g.unlock();
                    return (unkept || mine < 0) && store(), true;
                }
                next = std::move(asked.front()), asked.pop_front(), rests = -1;
                std::lock_guard<std::mutex> h(writing);
                answers_to = next.first, stopped = false;
            }
            const auto &[from, line] = next;
            if (line.rfind("GEN ", 0)) {
                send(from, "FAIL what is " + line.substr(0, 20));
                continue;
            }
            std::vector<int> ids;
            Taste taste;
            for (const char *p = line.c_str() + 4; *p;) {
                p += std::strspn(p, " ");
                if (*p >= 'a' && *p <= 'z') {
                    const size_t n = std::strcspn(p, " ");
                    taste.take({p, n}), p += n;
                    continue;
                }
                char *end;
                const long v = std::strtol(p, &end, 10);
                if (end == p)
                    break;
                ids.push_back(v), p = end;
            }
            if (ids.size() < 3) {
                send(from, "FAIL no text");
                continue;
            }
            m.like(taste);
            const u32 most = ids[0], shared = ids[1];
            ids.erase(ids.begin(), ids.begin() + 2);
            answer(ids, most, shared, [&, from = from](const std::string &l) { send(from, l); });
        }
        return true;
    }
};
