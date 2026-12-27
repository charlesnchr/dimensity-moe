// Holds the app's connections while the engine comes and goes. The engine needs most of the phone's memory, so it starts when
// somebody asks or is about to, and ends by itself when nobody has for a while, see serve.h. The app speaks the same protocol:
//
//   > WAKE                       < LOAD seconds usual      while the engine starts
//   > REST seconds               the engine may leave after so long
//   > ROOM mib                   it shall leave this much memory to others. The next engine hears of it too
//
// The keeper greets the app itself, and passes everything else on.
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

struct Keeper {
    std::string hello, secret;       // What it says to the app, and what the app has to know.
    int port, inside;                // Where the app asks, and where the engine listens.
    std::function<pid_t()> begin;    // Start an engine.
    double usual = 18;               // Seconds that a start takes, from the last one.

    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static int joined(int port) { // A connection to the engine, or -1.
        const int s = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), yes = 1;
        sockaddr_in there{};
        there.sin_family = AF_INET, there.sin_port = htons(port), there.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::connect(s, reinterpret_cast<sockaddr *>(&there), sizeof there))
            return ::close(s), -1;
        ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof yes);
        return s;
    }
    static bool send(int to, const std::string &all) {
        for (size_t at = 0; at < all.size();) {
            const ssize_t n = ::send(to, all.data() + at, all.size() - at, MSG_NOSIGNAL);
            if (n <= 0)
                return false;
            at += n;
        }
        return true;
    }

    std::mutex lock{};
    pid_t engine = 0;
    double since = 0;
    bool ready = false;
    int failures = 0; // Starts in a row that led to nothing.
    // Start the engine if there is none. One that is about to leave does not hear that it is wanted again, and takes a moment to
    // be gone. So `watch` starts the next one then.
    void wake() {
        std::lock_guard<std::mutex> g(lock);
        wanted = now(), start_if_wanted();
    }
    void watch() {
        std::lock_guard<std::mutex> g(lock);
        start_if_wanted();
    }
    double wanted = -1e9; // When somebody last wanted one.
    static constexpr double LEAVES = 4; // Seconds that an engine takes to go at most.
    void start_if_wanted() {
        if (look(); !engine && now() - wanted < LEAVES)
            engine = begin(), since = now(), ready = false, wanted = -1e9;
    }
    // See what became of it. The caller has the lock.
    void look() {
        if (!engine)
            return;
        int how = 0;
        if (::waitpid(engine, &how, WNOHANG) == engine) {
            std::printf("the engine ended with %d after %.0f s\n", WIFEXITED(how) ? WEXITSTATUS(how) : -WTERMSIG(how), now() - since);
            failures = ready ? 0 : failures + 1, engine = 0, ready = false;
        } else if (!ready)
            if (const int s = joined(inside); s >= 0)
                ::close(s), ready = true, failures = 0, usual = now() - since;
    }

    // One of the app's connections.
    void serve(int app) {
        int in = -1, tries = 0;
        bool known = false, greeted = false, heard = false; // The last: whether the engine has said anything about the question.
        std::string from_app, from_in, waiting, asked;
        double told = 0;
        std::string rest, room; // The app said this and the engine does not know it yet, and what it said last about memory.
        const auto hail = [&] { return greeted ? "" : "PENKNIFE1 " + secret + "\n" + room; }; // What a new engine has to hear first.
        std::string part(1 << 16, 0);
        const auto lines = [](std::string &rest, const auto &each) {
            size_t from = 0;
            for (size_t cut; (cut = rest.find('\n', from)) != rest.npos; from = cut + 1)
                each(rest.substr(from, cut - from));
            rest.erase(0, from);
        };
        const auto leave = [&] {
            if (in >= 0)
                ::close(in);
            in = -1, greeted = false;
        };
        for (bool here = true; here;) {
            pollfd both[2] = {{app, POLLIN, 0}, {in, POLLIN, 0}};
            ::poll(both, in >= 0 ? 2 : 1, waiting.empty() && rest.empty() ? 5000 : 250);
            if (both[0].revents) {
                const ssize_t n = ::recv(app, part.data(), part.size(), 0);
                if (n <= 0 || from_app.size() > (4u << 20))
                    break;
                from_app.append(part, 0, n);
                lines(from_app, [&](const std::string &line) {
                    if (!known) {
                        known = line == "PENKNIFE1 " + secret || (secret.empty() && line.rfind("PENKNIFE1", 0) == 0);
                        here = here && known && send(app, "HELLO " + hello + "\n");
                    } else if (line == "STOP") {
                        if (!waiting.empty())
                            waiting.clear(), asked.clear(), here = send(app, "DONE stopped {}\n");
                        else if (in >= 0)
                            send(in, "STOP\n");
                    } else if (line == "WAKE") {
                        wake(), rest.clear();
                        if (in >= 0)
                            send(in, "WAKE\n");
                    } else if (line.rfind("REST", 0) == 0) {
                        rest = line;
                    } else if (line.rfind("ROOM", 0) == 0) {
                        room = line + "\n";
                        if (in >= 0)
                            send(in, room);
                    } else
                        waiting = line, tries = 0, told = 0, rest.clear();
                });
                if (!here)
                    break;
            }
            if (in >= 0 && both[1].revents) {
                const ssize_t n = ::recv(in, part.data(), part.size(), 0);
                if (n <= 0) {
                    leave(), from_in.clear();
                    if (!asked.empty() && !heard && ++tries < 3) // It was just about to leave.
                        waiting = asked;
                    else if (!asked.empty())
                        here = send(app, "FAIL The model stopped in the middle, and starts again\n");
                    asked.clear();
                } else {
                    std::string out;
                    from_in.append(part, 0, n);
                    lines(from_in, [&](const std::string &line) {
                        if (line.rfind("HELLO", 0) == 0)
                            return;
                        heard = true, out += line + "\n";
                        if (line.rfind("DONE", 0) == 0 || line.rfind("FAIL", 0) == 0)
                            asked.clear();
                    });
                    here = here && send(app, out);
                }
            }
            if (!rest.empty()) { // An engine that is not there needs no rest, and one that starts hears of it afterwards.
                std::unique_lock<std::mutex> g(lock);
                look();
                const bool any = engine, there = ready;
                g.unlock();
                if (!any)
                    rest.clear();
                else if (there && (in >= 0 || (in = joined(inside)) >= 0))
                    send(in, hail() + rest + "\n"), greeted = true, rest.clear();
            }
            if (waiting.empty())
                continue;
            wake();
            bool on;
            double took;
            {
                std::lock_guard<std::mutex> g(lock);
                on = ready, took = now() - since;
                if (failures >= 3) {
                    failures = 0, waiting.clear();
                    here = send(app, "FAIL The model could not start. Is there enough free memory?\n");
                    continue;
                }
            }
            if (on && (in >= 0 || (in = joined(inside)) >= 0)) {
                if (send(in, hail() + waiting + "\n")) {
                    asked = waiting, heard = false, greeted = true, waiting.clear();
                    std::lock_guard<std::mutex> g(lock);
                    wanted = -1e9; // It has what it was wanted for.
                } else
                    leave();
            } else if (now() - told > 1) {
                told = now();
                char line[80];
                std::snprintf(line, sizeof line, "LOAD %.0f %.0f\n", took, usual);
                here = send(app, line);
            }
        }
        leave(), ::close(app);
    }
    // Serve for good. Returns only when the port cannot be had.
    bool run() {
        const int door = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), yes = 1;
        ::setsockopt(door, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        sockaddr_in at{};
        at.sin_family = AF_INET, at.sin_port = htons(port), at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::bind(door, reinterpret_cast<sockaddr *>(&at), sizeof at) || ::listen(door, 8))
            return std::printf("FAIL port %d: %s\n", port, std::strerror(errno)), false;
        std::printf("keeping port %d\n", port);
        std::thread([this] {
            for (;; ::usleep(500000))
                watch();
        }).detach();
        for (int one; (one = ::accept4(door, nullptr, nullptr, SOCK_CLOEXEC)) >= 0 || errno == EINTR || errno == ECONNABORTED;) {
            if (one < 0)
                continue;
            ::setsockopt(one, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof yes);
            std::thread([this, one] { serve(one); }).detach();
        }
        return false;
    }
};
