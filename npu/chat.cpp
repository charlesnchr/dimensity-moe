// Qwen4 with all 40 layers on the NPU, and a drafter that guesses the next words. The CPU looks up words, chooses experts,
// keeps the states and picks the reply.
// usage: chat GRAMS PLACES FLOOR NEW IDS
//
// Run it where join.py's, steps.py's and prompt.py's files are. GRAMS is the 2-bit table of n-gram embeddings, PLACES how many
// experts a layer holds on average, FLOOR the MiB that Android must have left, NEW the most tokens to write, and IDS a file
// with the token numbers of a prompt in every line. Settings such as "WIDTH=1 " may come before them, and a reply to follow
// after a bar.
// A prompt is read by prompt.h, many tokens at a time. Then a pass takes the last word and the drafter's guesses. A guess
// counts only if the result before it agrees, so the reply is the same as without them. The networks of a pass are those of
// steps.h: a few for each kind of layer, which differ in how many tokens and experts they take.
//
// Settings in the environment: WIDTH is the most tokens a pass, and FIXED the
// ms of a pass that do not depend on its tokens. With TRACE, it
// saves the residual in the middle of every layer for every sixteenth token of the prompt, to compare with whole.py, in
// trace.bin and, for the texts after the first, trace.1.bin and so on. FORCE
// needs LOTS=0 and is a file with the residuals of all tokens. What it holds replaces each residual once it is saved, so that
// every layer starts right. Settings for prompts are in prompt.h.
// TOP is how many experts each token uses, 8 unless set. HOT and WARM are how many experts of a layer have the first form, and the first two. GIVES and MAIN limit the places that are
// taken at once, and SPARE is what `grow` leaves above FLOOR. SIZES is the most slots that a network may have.
// AHEAD is the most experts of a layer that are read early on a guess, 0 for none. SWAP=1 lets Android swap this program out, see warm.h.
#include "form.h"
#include "sights.h"
#include "steps.h"
#include "taste.h"
#include "warm.h"
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <malloc.h>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <sched.h>
#include <sys/resource.h>
#include <thread>

constexpr u32 MOST = 8, SLOTS = 64, ROWS = 8; // The most tokens and experts of any network, and the rows of the drafter.
constexpr u32 H = 2048, LAYERS = 40, EXPERTS = 256, WORDS = 248320, FULL_TOP = 8;
static u32 TOP = FULL_TOP; // Experts a token. Qwen made the model for 8. With 6 it is faster and less exact.
constexpr u32 PAIR = 2, EACH = 8, WIDE = 256, VALUES = 32, DIM = 128, MIB = 1 << 20, SLICES = 8;
// How many tokens a text may have, with the pass's own, and where the values start in the buffer of an attention layer. Longer
// texts need other networks, which are only loaded when a prompt wants them. Then the CPU chooses for each token what it looks at,
// as in sights.h. The cache lies in blocks of BLOCK tokens, which have the four lines of keys and values one behind the other.
// The networks for replies see PLACES of it, copied to where they look. The drafter sees the last LONG tokens.
constexpr u32 USUALLY = 1024, LONG = 4096, BLOCK = 2048, MOST_BLOCKS = 16, SMALLER = 3576, PLACES = 5624; // As in steps.py and prompt.py.
static u32 SPAN = USUALLY, PAST = SPAN - MOST, blocks = 0;
static u32 &MEMORY = SPAN; // of the drafter
static bool is_long() { return SPAN == LONG; }
static void allow_long(u32 tokens) { SPAN = LONG, blocks = std::max(blocks, (tokens + BLOCK - 1) / BLOCK), PAST = blocks * BLOCK; }
constexpr size_t INDEX_ROWS = 5 * Sights::SHORT, LINE = 2 * WIDE; // Bytes of a key or value.
constexpr size_t SEEN_BYTES = 2 * PAIR * LINE * PLACES, INDEX_BYTES = INDEX_ROWS * H * 2, BLOCK_BYTES = 2 * PAIR * LINE * BLOCK;
static size_t cache_bytes() { return is_long() ? SEEN_BYTES + INDEX_BYTES : 2 * PAIR * LINE * SPAN; }
// Where line `k` of the cache has token `t`, in bytes from the start of the cache.
static size_t cached(u32 k, u32 t) { return is_long() ? t / BLOCK * BLOCK_BYTES + (size_t(k) * BLOCK + t % BLOCK) * LINE : (size_t(k) * SPAN + t) * LINE; }
// What a DeltaNet layer leaves behind, in bytes from its start. An attention layer leaves the keys and then the values of both
// heads, 16 KiB apart.
constexpr u32 UPDATE = 131072, KEYS_AT = 196608, RATE = 262144, BACK = 266240, KEPT_BYTES = 270336;
constexpr u32 DEEP = 5, RANK = 256, BEST = 16; // of the drafter
// Words that a draft may use whatever the text, in how many parts the network scores them, and the most usual of them.
constexpr u32 LISTED = 65536, IN_PARTS = 4, EACH_PART = LISTED / IN_PARTS, USUAL_WORDS = 24576;
constexpr u32 TAPPED[DEEP] = {20, 24, 28, 32, 36};              // It reads the mixed stream at the start of these layers.
constexpr int END = 248046, EOS = 248044;
static bool full(u32 layer) { return layer % 4 == 3; }
// The networks of prompt.h, and how many of each it needs.
static const std::map<std::string, u32> WIDE_NETWORKS{{"mix", 2}, {"delta", 1}, {"state", 1}, {"near", 1}, {"attention", 1}, {"ask", 1}, {"look", 1}, {"out", 1}, {"feed", 1}, {"grams", 1}, {"taps", 1}, {"known", 1}};
static bool is_wanted(const std::string &wide) { return is_long() ? wide != "near" && wide != "attention" : wide != "look" && wide != "ask"; }

// Give back what the allocator keeps of memory that was freed. Loading the networks leaves 190 MB of it.
static void tidy() { mallopt(M_PURGE, 0); }
// A line of Android's account of the phone's memory, in MiB.
static size_t memory(const char *what) {
    size_t kb = 0;
    char line[128];
    FILE *f = std::fopen("/proc/meminfo", "r");
    while (std::fgets(line, sizeof line, f) && (std::strncmp(line, what, std::strlen(what)) || !std::sscanf(std::strchr(line, ':'), ": %zu", &kb)))
        ;
    std::fclose(f);
    return kb >> 10;
}
static size_t available() { return memory("MemAvailable:"); }
// The memory in buffers that this process shares with the NPU, by name. Android does not count it as the process's own.
static void show_buffers(const char *when) {
    std::map<std::string, std::pair<int, size_t>> all;
    std::set<ino_t> seen;
    DIR *d = opendir("/proc/self/fd");
    while (const dirent *e = readdir(d)) {
        char name[256];
        const ssize_t n = readlinkat(dirfd(d), e->d_name, name, 255);
        struct stat is{};
        if (n <= 0 || (name[n] = 0, !std::strstr(name, "dmabuf")) || fstat(std::atoi(e->d_name), &is) || !seen.insert(is.st_ino).second)
            continue;
        auto &one = all[name];
        ++one.first, one.second += lseek(std::atoi(e->d_name), 0, SEEK_END);
    }
    closedir(d);
    std::printf("  %zu MiB available %s:", available(), when);
    // What the kernel uses for itself: its tables of pages for the NPU, and its lists.
    char line[128];
    if (FILE *f = std::fopen("/proc/meminfo", "r")) {
        for (size_t kb = 0; std::fgets(line, sizeof line, f);)
            for (const char *which : {"SecPageTables", "SUnreclaim", "VmallocUsed"})
                if (!std::strncmp(line, which, std::strlen(which)) && std::sscanf(std::strchr(line, ':') + 1, "%zu", &kb) == 1)
                    std::printf(" %s %zu MiB,", which, kb >> 10);
        std::fclose(f);
    }
    for (const auto &[name, one] : all)
        if (one.second > 8 << 20)
            std::printf(" %s x%d %zu MiB,", name.c_str(), one.first, one.second >> 20);
    std::printf("\n");
}
static double setting(const char *name, double otherwise) {
    const char *v = std::getenv(name);
    return v ? std::atof(v) : otherwise;
}
// A core that sleeps takes up to 0.6 ms to wake, and the main thread would wait for that after each of the NPU's runs.
// So three threads of the lowest priority keep three cores busy. Any other thread takes the core from them at once.
constexpr int AWAKE[] = {7, 6, 5};
static std::atomic<bool> calm{true};         // Whether the threads that keep cores awake wait instead of counting.
static std::atomic<bool> others_rest{false}; // While prompt.h keeps the cores busy itself.
static std::atomic<bool> idle{false};        // While a server has nothing to do. Then all of these sleep, to spare the battery.
static void on_awake_cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int core : AWAKE)
        CPU_SET(core, &set);
    sched_setaffinity(0, sizeof set, &set);
}
static void on_other_cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    CPU_SET(6, &set);
    sched_setaffinity(0, sizeof set, &set);
}
static void stay_awake() {
    for (int core : AWAKE)
        std::thread([core] {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(core, &set);
            sched_param none{};
            sched_setaffinity(0, sizeof set, &set), sched_setscheduler(0, SCHED_IDLE, &none);
            for (volatile u32 n = 0;; n = n + 1)
                if (idle) {
                    idle.wait(true);
                } else if (calm) { // The core counts as busy and keeps its clock, but does nothing. It wakes every 0.1 ms or so.
                    __builtin_arm_wfe();
                    if (others_rest && core != 7)
                        usleep(1000);
                } else if (n % 4096 == 0 && others_rest && core != 7)
                    usleep(1000);
        }).detach();
    // The flash sleeps too. After 5 ms without work a read of an expert takes 1.5 ms, and 0.8 with a small one every ms. More of
    // them would make it 0.7, but slow the NPU by 4%.
    std::thread([] {
        int f = open("small.bits", O_RDONLY | O_DIRECT | O_CLOEXEC); // The others may have holes, and those are not in the flash.
        if (f < 0)
            f = open("experts.bits", O_RDONLY | O_DIRECT | O_CLOEXEC);
        void *p = nullptr;
        constexpr size_t LITTLE = 4096;
        if (f < 0 || posix_memalign(&p, 4096, LITTLE))
            std::printf("FAIL no experts.bits\n"), _exit(1);
        for (off_t i = 0; pread(f, p, LITTLE, i * 4096) == ssize_t(LITTLE); i = (i + 7919) % 1000000)
            idle.wait(true), usleep(1000);
    }).detach();
}

// Threads that share out numbered jobs. `run` works too and waits, `start` leaves the jobs to the threads.
class Pool {
    std::vector<std::thread> threads;
    std::mutex m;
    std::condition_variable wake;
    std::function<void(u32)> work;
    std::atomic<u32> next{0}, left{0};
    u32 count = 0, round = 0, busy = 0;
    bool called = false; // Whether a thread of this round has woken the others.

    void take() {
        for (u32 i; (i = next++) < count;)
            work(i), --left;
    }

  public:
    // Threads without `fast` may land on a small core, which the phone keeps at 300 MHz while its display is off.
    explicit Pool(u32 n, bool fast = false) {
        for (u32 i = 0; i < n; ++i)
            threads.emplace_back([this, fast] {
                if (fast)
                    on_awake_cores();
                u32 seen = 0;
                for (bool first;;) {
                    {
                        std::unique_lock<std::mutex> l(m);
                        wake.wait(l, [&] { return round != seen; });
                        seen = round, ++busy, first = !called, called = true;
                    }
                    if (first) // Waking all of them would cost the main thread 0.1 ms.
                        wake.notify_all();
                    take();
                    std::lock_guard<std::mutex> l(m);
                    --busy;
                }
            });
    }
    void wait() {
        while (left)
            std::this_thread::yield();
    }
    void start(u32 n, std::function<void(u32)> f) {
        wait();
        for (;;) { // A thread that woke late may still be looking for work in the round before.
            std::lock_guard<std::mutex> l(m);
            if (busy)
                continue;
            work = std::move(f), count = n, left = n, next = 0, ++round, called = false;
            break;
        }
        wake.notify_one();
    }
    void finish() { take(), wait(); } // Help with what was started.
    void run(u32 n, std::function<void(u32)> f) { start(n, std::move(f)), finish(); }
};

// Threads that read pieces of experts from flash.
class Reader {
  public:
    struct Job {
        u32 layer, expert, place, piece, many;
    };
    Reader(u32 n, std::function<void(const Job &)> f) : work(std::move(f)) {
        for (u32 i = 0; i < n; ++i)
            std::thread([this] {
                on_awake_cores();
                for (bool aside = false;;) {
                    std::unique_lock<std::mutex> l(m);
                    wake.wait(l, [&] { return !jobs.empty(); });
                    const Job j = jobs.front();
                    jobs.pop_front();
                    const bool last = jobs.empty() && !maybe.empty();
                    l.unlock();
                    if (last)
                        quiet.notify_all();
                    if (others_rest != aside) // While a prompt is read, its own threads need most of the cores.
                        (aside = others_rest) ? on_other_cores() : on_awake_cores();
                    work(j);
                }
            }).detach();
        for (u32 i = 0; i < 8; ++i) // These read guesses, while nothing urgent waits.
            std::thread([this] {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int core = 0; core < 4; ++core) // On the others they slow the NPU's driver down, and every run by up to a fifth.
                    CPU_SET(core, &set);
                sched_setaffinity(0, sizeof set, &set);
                for (;;) {
                    std::unique_lock<std::mutex> l(m);
                    quiet.wait(l, [&] { return jobs.empty() && !maybe.empty(); });
                    const Job j = maybe.front();
                    maybe.pop_front(), l.unlock();
                    work(j);
                }
            }).detach();
    }
    // What is only expected to be needed goes to the end of the queue.
    void add(u32 layer, u32 expert, u32 place, u32 many, bool urgent = true) {
        {
            std::lock_guard<std::mutex> l(m);
            for (u32 k = 0; k < many; ++k)
                if (const Job j{layer, expert, place, k, many}; urgent)
                    jobs.push_front(j);
                else
                    jobs.push_back(j);
        }
        wake.notify_all();
    }
    // Forget the jobs of a layer that nobody has begun and that `useless` names. They are in one piece each. Returns them.
    template <class F> std::vector<Job> cancel(u32 layer, F useless) {
        std::vector<Job> gone;
        std::lock_guard<std::mutex> l(m);
        for (auto j = jobs.begin(); j != jobs.end();)
            if (j->layer == layer && j->many == 1 && useless(j->expert))
                gone.push_back(*j), j = jobs.erase(j);
            else
                ++j;
        return gone;
    }
    // Read an expert that may be wanted, while nothing urgent waits.
    void guess(u32 layer, u32 expert, u32 place, u32 many) {
        {
            std::lock_guard<std::mutex> l(m);
            for (u32 k = 0; k < many; ++k)
                maybe.push_back({layer, expert, place, k, many});
        }
        quiet.notify_all();
    }
    // Now it is known which guesses for a layer were right. Those become urgent. Of the others, those that nobody has begun are
    // forgotten. Returns their experts.
    template <class F> std::vector<u32> decide(u32 layer, F right) {
        std::vector<u32> gone;
        bool any = false;
        {
            std::lock_guard<std::mutex> l(m);
            u32 left[256] = {};
            for (const Job &j : maybe)
                left[j.expert] += j.layer == layer;
            for (auto j = maybe.begin(); j != maybe.end();) {
                const bool good = j->layer == layer && right(j->expert);
                if (good)
                    jobs.push_front(*j), any = true;
                else if (j->layer != layer || left[j->expert] < j->many) {
                    ++j;
                    continue;
                } else if (!j->piece)
                    gone.push_back(j->expert);
                j = maybe.erase(j);
            }
        }
        if (any)
            wake.notify_all();
        return gone;
    }
    // Do one job, if there is one.
    bool help() {
        std::unique_lock<std::mutex> l(m);
        if (jobs.empty())
            return false;
        const Job j = jobs.front();
        jobs.pop_front();
        const bool last = jobs.empty() && !maybe.empty();
        l.unlock();
        if (last)
            quiet.notify_all();
        return work(j), true;
    }

  private:
    std::function<void(const Job &)> work;
    std::mutex m;
    std::condition_variable wake, quiet;
    std::deque<Job> jobs, maybe; // `maybe` has what is only a guess of `Model::forecast`.
};

// Turns tokens into the n-gram embedding. The table has 30 records of four rows in each page of 4 KiB.
struct Grams {
    int64_t times[3], offsets[16], sizes[16];
    struct Shard {
        float unit;
        int8_t book[2][16];
    } shard[128];
    int file;
    static constexpr int64_t EACH_SHARD = 1250028;
    Grams(const char *book, const char *table) {
        const auto raw = whole<char>(book);
        file = open(table, O_RDONLY | O_CLOEXEC);
        if (raw.size() != 280 + sizeof shard || file < 0 || lseek(file, 0, SEEK_END) != 5461458944)
            std::printf("FAIL no table of n-grams\n"), _exit(1);
        std::memcpy(times, &raw[0], 24), std::memcpy(offsets, &raw[24], 128), std::memcpy(sizes, &raw[152], 128);
        std::memcpy(shard, &raw[280], sizeof shard);
        posix_fadvise(file, 0, 0, POSIX_FADV_RANDOM);
    }
    struct Record {
        uint8_t codes[2][4][16];
        half scale[4];
    };
    // The row of one of the 16 parts for a word after two others.
    int64_t row_of(const std::array<int, 3> &words, u32 head) const {
        int64_t context[3] = {words[0], EOS, EOS}, mixed = 0;
        if (words[1] != EOS)
            context[1] = words[1], context[2] = words[2];
        for (u32 i = 0; i < 2 + head / 8; ++i)
            mixed ^= int64_t(uint64_t(context[i]) * uint64_t(times[i]));
        const int64_t row = mixed % sizes[head];
        return row + (row < 0 ? sizes[head] : 0) + offsets[head];
    }
    static off_t place(int64_t row) { return row / 4 / 30 * 4096 + row / 4 % 30 * sizeof(Record); }
    static std::array<int, 3> last_of(const std::vector<int> &text, size_t t) { return {text[t], t >= 1 ? text[t - 1] : EOS, t >= 2 ? text[t - 2] : EOS}; }
    // Have the flash bring all parts for a word that may come next.
    void expect(const std::array<int, 3> &words) const {
        for (u32 head = 0; head < 16; ++head)
            posix_fadvise(file, place(row_of(words, head)), sizeof(Record), POSIX_FADV_WILLNEED);
    }
    // One of the 16 parts of 128 values for token `t` of the text.
    void part(const std::vector<int> &text, size_t t, u32 head, half *to) const {
        const int64_t row = row_of(last_of(text, t), head);
        Record record;
        if (pread(file, &record, sizeof record, place(row)) != sizeof record)
            std::printf("FAIL cannot read the table of n-grams\n"), _exit(1);
        const Shard &s = shard[row / EACH_SHARD];
        // Shards hold a whole number of groups, so a row's place in its group is the same in the table and in a shard.
        const float scale = float(record.scale[row % 4]) * s.unit;
        for (u32 b = 0; b < 2; ++b)
            for (u32 j = 0; j < 16; ++j)
                for (u32 k = 0; k < 2; ++k) {
                    const uint8_t code = record.codes[b][row % 4][j];
                    to[b * 64 + 2 * j + k] = s.book[k][code & 15] * scale;
                    to[b * 64 + 32 + 2 * j + k] = s.book[k][code >> 4] * scale;
                }
    }
};

// S = S * exp(-2 * sum of rates) + sum of u_t k_t' * exp(-2 * later rates), for one head and the accepted tokens.
static void advance(half *state, const half *update, const half *key, const half *rate, u32 tokens) {
    float left[MOST], later = 0;
    for (u32 t = tokens; t-- > 0; later += rate[t])
        left[t] = std::exp(-2 * later);
    const float32x4_t lost = vdupq_n_f32(std::expm1(-2 * later));
    float keys[MOST][DIM];
    for (u32 t = 0; t < tokens; ++t)
        for (u32 i = 0; i < DIM; ++i)
            keys[t][i] = key[t * DIM + i];
    for (u32 j = 0; j < DIM; ++j, state += DIM) {
        float32x4_t u[MOST];
        for (u32 t = 0; t < tokens; ++t)
            u[t] = vdupq_n_f32(update[t * DIM + j] * left[t]);
        for (u32 i = 0; i < DIM; i += 8) {
            const float16x8_t s = vld1q_f16(state + i);
            float32x4_t a = vcvt_f32_f16(vget_low_f16(s)), b = vcvt_high_f32_f16(s);
            a = vfmaq_f32(a, a, lost), b = vfmaq_f32(b, b, lost);
            for (u32 t = 0; t < tokens; ++t)
                a = vfmaq_f32(a, u[t], vld1q_f32(keys[t] + i)), b = vfmaq_f32(b, u[t], vld1q_f32(keys[t] + i + 4));
            vst1q_f16(state + i, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
        }
    }
}

// A thread that asks the flash for what the next pass will read, while the guesses are still being made.
class Ahead {
    std::mutex m;
    std::condition_variable wake;
    std::deque<std::array<int, 3>> jobs;

  public:
    template <class F> explicit Ahead(F ask) {
        std::thread([this, ask] {
            on_awake_cores();
            for (;;) {
                std::unique_lock<std::mutex> l(m);
                wake.wait(l, [&] { return !jobs.empty(); });
                const auto words = jobs.front();
                jobs.pop_front(), l.unlock(), ask(words);
            }
        }).detach();
    }
    void add(const std::array<int, 3> &words) {
        { std::lock_guard<std::mutex> l(m); jobs.push_back(words); }
        wake.notify_one();
    }
};

struct Model {
    using Buffers = std::map<std::string, Buffer *>;
    static constexpr u32 FORMS = 3;
    static constexpr const char *FORM[FORMS] = {"experts", "small", "tiny"}; // Their files.
    struct Layer { // The experts of one layer, held for the step after it.
        // Experts come in up to three forms, the smaller the less chats use them. Those with the last form come and go, and
        // the others stay. With one form all come and go.
        struct Form {
            size_t at = 0, place = 0;       // Where the layer begins in the file, and the bytes of an expert there.
            const u32 *start = nullptr;     // [expert, 27]
            const u32 *table = nullptr;     // 3 * 6 words of code table, for all of the layer's experts.
            const char *scales = nullptr;   // [expert, 6144]
            // What an expert really takes. The unit wants the scales behind it at a multiple of 1,024 bytes.
            size_t size(u32 e) const { return (size_t(start[e * 27 + 26]) * 32 + 1023) / 1024 * 1024; }
        } form[FORMS];
        std::vector<uint8_t> small = std::vector<uint8_t>(EXPERTS); // The form of each expert.
        u32 fixed = 0;                                              // Places that never change, before the others.
        size_t each = 0;                                            // Bytes of a place that changes, for the largest form that may come there.
        std::vector<size_t> begins, scales;                         // Where it and its scales begin in their buffer.
        size_t bytes = 0;                                           // What the places of the first buffer take.
        // Places that were added later lie in further buffers, BANK in each. A network has to be shown each buffer, which takes 6 ms.
        static constexpr u32 BANK = 16;
        u32 first = 0; // The places of the first buffer.
        std::vector<char *> more;
        std::vector<Buffer *> banks; // The same ones.
        u32 bank_of(u32 p) const { return p < first || p == places ? 0 : 1 + (p - first) / BANK; }
        char *held(u32 p) const { return p < first ? arena->held_experts : more[(p - first) / BANK]; }
        Arena *arena = nullptr;
        std::vector<int> where = std::vector<int>(EXPERTS, -1), who;
        u32 places = 0;
        std::vector<float> worth = std::vector<float>(EXPERTS); // of each expert, held or not
        std::unique_ptr<std::atomic<int>[]> coming;             // Pieces of each place that are still on their way.
        std::vector<Loads::Part> parts;                         // 3 for each place, then those of zeros
        std::vector<int> was = std::vector<int>(EXPERTS, -1);   // For an expert read as a guess: which one it took the place of.
        std::vector<char> guessed = std::vector<char>(EXPERTS); // Whether it came as a guess and nobody has wanted it yet.
        // In the experts' buffer. An expert's scales lie behind its weights.
        size_t place_at(u32 p) const { return (p < first ? arena->places : 0) + begins[p]; }
        size_t scales_at(u32 p) const { return (p < first ? arena->places : 0) + scales[p]; }
    };
    Buffers buffers;
    std::map<std::string, char *> held; // Where the CPU sees each buffer.
    Common common;
    std::vector<Arena> arenas = std::vector<Arena>(LAYERS + 1); // What each step needs of its own.
    enum Kind { FIRST, WORDS_TOO, DELTA, ATTENTION, LAST, LOOKS, KINDS }; // For long texts, attention has the first half of a step and LOOKS the rest.
    static Kind kind(u32 step) { return step == 0 ? FIRST : step == 1 ? WORDS_TOO : step == LAYERS ? LAST : full(step) ? ATTENTION : DELTA; }
    std::vector<std::unique_ptr<Shared>> nets[KINDS]; // By tokens, then by experts.
    // For long texts, by attention layer: what it chooses with, where its network sees what, and the last pass's queries and keys.
    std::vector<Sights> sights = std::vector<Sights>(LAYERS / 4);
    std::vector<Places> seen = std::vector<Places>(LAYERS / 4);
    std::vector<half> short_ones = std::vector<half>(LAYERS / 4 * MOST * INDEX_ROWS), gains;
    double sighting = 0, moved = 0;
    std::vector<u32> order;          // The experts of each layer by how often chats use them.
    std::vector<uint8_t> next_eight; // Some layers want more different experts than others. This names those that get the next eight places.
    u32 forms = 1;                   // Of experts.
    std::unique_ptr<Shared> for_rows[2][2][2];        // For prompts: whether attention follows, which host, and light or heavy.
    std::unique_ptr<Session> drafter;
    // For prompt.h: where the large matrices of each step lie in its constants, as the words of a load.
    struct Dense {
        uint64_t at, bytes;
        u32 matrix[10][16];
    };
    std::vector<Dense> dense;
    std::vector<Layer> layers = std::vector<Layer>(LAYERS);
    struct Store { // The files of all experts in one form.
        int bits = -1;
        std::vector<char> index;
        std::vector<u32> tables; // 3 * 6 words for the experts of each layer.
        const char *scales = nullptr;
    } stores[FORMS];
    const half *scale_of(u32 l, u32 e) const { return reinterpret_cast<const half *>(layers[l].form[layers[l].small[e]].scales + size_t(e) * 6144); }
    std::vector<int> text;
    int words, finer;
    std::vector<half> word_scales;
    std::vector<int32_t> finer_at; // The row of words.finer with 1/254 steps for this word, or -1.
    const int8_t *before = nullptr;
    const half *before_scale = nullptr;
    // Rows of the listed words, and the embeddings of the usual ones. They lie in a buffer like those of the NPU, because Android
    // never swaps such a buffer out. It does so with the rest of a program as soon as memory gets tight.
    int8_t *after = nullptr, *before_short = nullptr, *often = nullptr;
    const int8_t *after_all = nullptr;               // The same as `after` for every word, in a file.
    const half *after_all_scale = nullptr;
    std::vector<int32_t> often_at = std::vector<int32_t>(WORDS, -1); // Their embeddings are in `often`.
    int8_t *often_finer = nullptr; // The finer rows of those that have one, in the order of `often`,
    std::vector<int32_t> often_finer_at = std::vector<int32_t>(USUAL_WORDS, -1); // and where.
    std::map<int, std::array<half, H>> seldom; // The embeddings of other words, once a text used them.
    std::vector<half> after_scale;
    std::vector<u32> shorter;
    // The drafter may also use every word that the text has said. The CPU scores those that are not in the list.
    std::vector<int32_t> listed_at = std::vector<int32_t>(WORDS, -1), said_row; // The latter is a word's row in said.q8.
    std::vector<float> said_scale, said_bias;                                   // of each row
    int said_file = -1;
    std::vector<int> said;
    std::vector<int8_t> said_rows;
    std::vector<char> is_said = std::vector<char>(WORDS);
    size_t noted = 0; // Words of the text that have been looked at.
    Grams grams;
    Pool pool{7}, aside{u32(setting("ASIDE", 3))}, readers{12}, pickers{3, true}; // `aside` keeps states while the NPU works. `readers` wait for flash.
    Ahead ahead{[this](const std::array<int, 3> &words) { grams.expect(words), expect(words[0]); }};
    u32 looked = 0;                      // Tokens of the next pass whose n-grams are being read.
    u32 pieces = 2;
    Reader flash{8, [this](const Reader::Job &j) {
                     fetch(j.layer, j.expert, j.place, j.piece, j.many), --layers[j.layer].coming[j.place];
                 }};
    std::atomic<bool> updated[LAYERS]{};
    half row[MOST][H]; // Embeddings of the pass's tokens.
    int row_of[MOST];
    u32 position = 0, learnt = 0; // Tokens in the states, and in the drafter's memory.
    double choosing = 0, running = 0, reading = 0, waiting = 0, looking = 0, picking = 0, drafting = 0, kinds[KINDS] = {};
    double slots_used = 0, slots_there = 0;
    double guessing = 0, embedding = 0;
    u32 missed = 0, tried = 0, renewed = 0, layers_late = 0;
    FILE *trace = nullptr, *force = nullptr;
    float later = 1, fade = 0.97f, fixed = 13.5, each = 1;

    template <class T = half> T *at(const std::string &name, size_t offset = 0) {
        return reinterpret_cast<T *>(held.at(name) + offset);
    }
    template <class T> static std::vector<T> part(const char *path, size_t count, size_t from) {
        std::vector<T> v(count);
        FILE *f = std::fopen(path, "rb");
        if (!f || std::fseek(f, from, SEEK_SET) || std::fread(v.data(), sizeof(T), count, f) != count)
            std::printf("FAIL %s is missing or too short\n", path), _exit(1);
        std::fclose(f);
        return v;
    }

    // A file in memory that Android can drop and read again.
    static const char *mapped(const char *path, size_t bytes) {
        const int f = open(path, O_RDONLY | O_CLOEXEC);
        struct stat is{};
        void *p = fstat(f, &is) || size_t(is.st_size) != bytes ? MAP_FAILED : mmap(nullptr, bytes, PROT_READ, MAP_SHARED, f, 0);
        if (p == MAP_FAILED)
            std::printf("FAIL %s is missing or has the wrong size\n", path), _exit(1);
        close(f);
        return static_cast<const char *>(p);
    }


    Model(const char *table, u32 many, size_t floor) : grams("grams.book", table) {
        std::fill(row_of, row_of + MOST, -1);
        word_scales = whole<half>("words.scale");
        order = whole<u32>("experts.order"), next_eight = whole<uint8_t>("experts.room");
        // How many experts of a layer have the first form, and how many the first two.
        forms = access("small.bits", R_OK) ? 1 : access("tiny.bits", R_OK) ? 2 : 3;
        constexpr size_t EACH_INDEX = 16 + EXPERTS * 27 * 4;
        for (u32 k = 0; k < forms; ++k) {
            const std::string own = FORM[k];
            Store &s = stores[k];
            s.bits = open((own + ".bits").c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC), s.index = whole<char>((own + ".index").c_str());
            s.tables = whole<u32>((own + ".tables").c_str()), s.scales = mapped((own + ".scale").c_str(), LAYERS * EXPERTS * 6144);
            if (s.bits < 0 || s.index.size() != LAYERS * EACH_INDEX || s.tables.size() != LAYERS * 18)
                std::printf("FAIL a file of %s is missing or has the wrong size\n", own.c_str()), _exit(1);
            for (u32 l = 0; l < LAYERS; ++l) {
                const char *p = &s.index[l * EACH_INDEX];
                Layer::Form &f = layers[l].form[k];
                std::memcpy(&f.at, p, 8), std::memcpy(&f.place, p + 8, 8);
                f.start = reinterpret_cast<const u32 *>(p + 16), f.table = &s.tables[l * 18], f.scales = s.scales + size_t(l) * EXPERTS * 6144;
            }
        }
        words = open("words.q8", O_RDONLY | O_CLOEXEC);
        finer = open("words.finer", O_RDONLY | O_CLOEXEC), finer_at.resize(WORDS);
        if (word_scales.size() != WORDS || order.size() != LAYERS * EXPERTS || words < 0 || pread(finer, finer_at.data(), WORDS * 4, 0) != WORDS * 4)
            std::printf("FAIL a file is missing or has the wrong size\n"), _exit(1);
        before = reinterpret_cast<const int8_t *>(mapped("links.before", size_t(WORDS) * (RANK + 2)));
        before_scale = reinterpret_cast<const half *>(before + size_t(WORDS) * RANK);
        after_all = reinterpret_cast<const int8_t *>(mapped("links.after", size_t(WORDS) * (RANK + 2)));
        after_all_scale = reinterpret_cast<const half *>(after_all + size_t(WORDS) * RANK);
        shorter = part<u32>("short.words", LISTED, 0);
        after_scale.resize(LISTED);
        const size_t finer_ones = std::count_if(shorter.begin(), shorter.begin() + USUAL_WORDS, [&](u32 id) { return finer_at[id] >= 0; });
        auto *tables = reinterpret_cast<int8_t *>((new Buffer(2 * size_t(LISTED) * RANK + (USUAL_WORDS + finer_ones) * size_t(H)))->lock());
        before_short = tables, after = before_short + size_t(LISTED) * RANK, often = after + size_t(LISTED) * RANK, often_finer = often + size_t(USUAL_WORDS) * H;
        for (u32 i = 0, finer_so_far = 0; i < LISTED; ++i) {
            const u32 id = shorter[i];
            listed_at[id] = i;
            if (i < USUAL_WORDS && (often_at[id] = i, finer_at[id] >= 0))
                often_finer_at[i] = finer_so_far++;
        }
        constexpr u32 SOME = 256;
        at_once(LISTED / SOME, 16, [&](u32 job) { // One after another these small reads take 2 s.
            for (u32 i = job * SOME; i < (job + 1) * SOME; ++i) {
                const u32 id = shorter[i];
                std::memcpy(&before_short[size_t(i) * RANK], before + size_t(id) * RANK, RANK), std::memcpy(&after[size_t(i) * RANK], after_all + size_t(id) * RANK, RANK);
                after_scale[i] = after_all_scale[id];
                if (i < USUAL_WORDS && (pread(words, &often[size_t(i) * H], H, off_t(id) * H) != H ||
                                        (finer_at[id] >= 0 && pread(finer, &often_finer[size_t(often_finer_at[i]) * H], H, WORDS * 4 + off_t(finer_at[id]) * H) != H)))
                    std::printf("FAIL cannot read word %u\n", id), _exit(1);
            }
        });
        posix_fadvise(words, 0, 0, POSIX_FADV_RANDOM), posix_fadvise(finer, 0, 0, POSIX_FADV_RANDOM);
        if (const int f = open("ahead.bin", O_RDONLY | O_CLOEXEC); f >= 0) { // In a buffer, which Android never swaps out.
            const size_t bytes = MIXES + GATES + LAYERS * EXPERTS * 4;
            char *to = (new Buffer(bytes))->lock();
            size_t have = 0;
            for (ssize_t n; have < bytes && (n = pread(f, to + have, bytes - have, have)) > 0;)
                have += n;
            if (close(f); have == bytes)
                forecaster = to;
            else
                std::printf("ahead.bin is too short, so no expert is read early\n");
        }
        said_row = part<int32_t>("said.rows", WORDS, 0), said_file = open("said.q8", O_RDONLY | O_CLOEXEC);
        said_scale = part<float>("said.rows", WORDS - LISTED, size_t(WORDS) * 4), said_bias = part<float>("said.rows", WORDS - LISTED, (2 * size_t(WORDS) - LISTED) * 4);
        if (said_file < 0 || lseek(said_file, 0, SEEK_END) != off_t(WORDS - LISTED) * H)
            std::printf("FAIL no said.q8\n"), _exit(1);
        std::printf("available before: %zu MiB\n", available());
        const double start = now();
        dense = whole<Dense>("dense.index");
        const int constants = open("dense.bits", O_RDONLY | O_CLOEXEC);
        if (dense.size() != LAYERS + 1 || constants < 0)
            std::printf("FAIL no dense.bits or dense.index\n"), _exit(1);
        // r, x and share alternate between two from one step to the next.
        for (const auto &[name, bytes] : std::map<std::string, size_t>{{"r0", 8 * H * MOST}, {"r1", 8 * H * MOST}, {"x0", 2 * H * MOST}, {"x1", 2 * H * MOST},
                                                                      {"share0", 4096}, {"share1", 4096}, {"given", 256 * SLOTS}, {"score", 2 * EXPERTS * MOST},
                                                                      {"cosine", 2 * WIDE * MOST}, {"sine", 2 * WIDE * MOST}, {"empty", 2 * SPAN},
                                                                      {"r2", 8 * H * MOST}, {"x2", 2 * H * MOST}, {"share2", 4096}, {"asked", 2 * INDEX_ROWS * MOST},
                                                                      {"index", is_long() ? INDEX_BYTES : 0}, {"mask", is_long() ? 2 * MOST * (PLACES + MOST) : 0},
                                                                      {"tap", (DEEP + 1) * Shared::TAP_BYTES}, {"words", 2 * H * MOST}, {"past", 9 * 8 * H},
                                                                      {"lately", 8 * H * MOST}, {"hidden", 2 * H * MOST}, {"scores", 2 * size_t(WORDS) * MOST},
                                                                      // For the first run of a network, before it knows any step.
                                                                      {"own", std::max<size_t>(is_long() ? SEEN_BYTES : cache_bytes(), MIB + 65536) + 65536}, {"kept", KEPT_BYTES}, {"scales", 6144 * SLOTS}})
            common.add(name, bytes + 4096);
        // Every shared network has a map.
        std::vector<std::string> names;
        const char *const CALLED[KINDS] = {"first", "words", "delta", is_long() ? "asks" : "attention", "last", "looks"};
        const auto kind_of = [&](const std::string &name) { return std::find_if(CALLED, CALLED + KINDS, [&](const char *c) { return name.rfind(c, 0) == 0; }) - CALLED; };
        DIR *here = opendir(".");
        while (const dirent *e = readdir(here))
            if (const std::string file = e->d_name; file.size() > 4 && file.ends_with(".map")) {
                const std::string name = file.substr(0, file.size() - 4);
                if (const auto k = kind_of(name); k != KINDS && (k != LOOKS || is_long()))
                    names.push_back(name);
            }
        closedir(here), std::sort(names.begin(), names.end());
        names.insert(names.end(), {"light", "heavy"});
        for (const char *copy : {"rows0", "rows1"}) // Of prompt.h: up to 1,024 rows for experts, and 32 slots' scales.
            common.add(std::string(copy) + ".in", 1024 * H * 2 + 48 * 2048 + 4096), common.add(std::string(copy) + ".out", 1024 * H * 2 + 4096);
        Shared::prepare(common, names);
        common.little = {{"given", 256 * SLOTS + 4096}, {"scales", 6144 * SLOTS + 4096}};
        common.open();
        for (const auto &[name, at] : common.at)
            held[name] = common.held + at;
        // One thread loads the networks, which keeps a core and the driver busy, and meanwhile another one makes room for the
        // experts and reads them, which waits for Android and the flash.
        u32 hosts_of[KINDS] = {};
        for (const std::string &name : names)
            if (const auto k = kind_of(name); k != KINDS)
                hosts_of[k] += access((name + ".program").c_str(), R_OK) != 0;
        furnishing = std::thread([=, this, hosts_of = std::to_array(hosts_of)] {
            furnish(many, floor, hosts_of.data(), constants, start), ready.set_value();
            settle_in();
            std::printf("%zu experts in place after %.1f s, %zu MiB available\n", places() * LAYERS, (now() - start) / 1e6, available());
            searched.wait(false); // Before that nobody may give large memory back, see `release`.
            constexpr size_t STILL = 400; // MiB that the main thread takes after this.
            widen(many, floor + size_t(setting("SPARE", 250)) + STILL, true);
        });
        std::vector<std::shared_ptr<Host>> hosts;
        std::vector<std::string> loaded;
        std::copy_if(names.begin(), names.end(), std::back_inserter(loaded), [&](const auto &n) { return kind_of(n) != KINDS; });
        std::erase_if(loaded, [](const auto &n) { return !access((n + ".program").c_str(), R_OK); });
        loaded.push_back(is_long() ? "draft.long" : "draft");
        for (const auto &[name, copies] : WIDE_NETWORKS)
            if (is_wanted(name))
                loaded.insert(loaded.end(), copies, name);
        std::thread([loaded] { // The flash can bring the next files while the driver looks at one.
            for (const std::string &name : loaded)
                if (const int f = open((name + ".net").c_str(), O_RDONLY | O_CLOEXEC); f >= 0)
                    readahead(f, 0, lseek(f, 0, SEEK_END)), close(f);
        }).detach();
        for (const std::string &name : loaded)
            Session::open_early(name + ".net");
        searched = true, searched.notify_all(), tidy();
        std::printf("networks loaded after %.1f s\n", (now() - start) / 1e6);
        for (const std::string &name : names) {
            if (kind_of(name) == KINDS)
                continue;
            nets[kind_of(name)].push_back(std::make_unique<Shared>(name, common, hosts));
            if (std::getenv("MEMORY"))
                show_buffers(("after " + name).c_str());
        }
        // Two of the networks for prompts run in the hosts for replies, which see the experts already.
        for (u32 full = 0; full < 2; ++full) {
            std::vector<std::shared_ptr<Host>> two;
            for (const auto &h : hosts)
                if (h->kind == CALLED[full ? ATTENTION : DELTA])
                    two.push_back(h);
            if (two.size() != 2)
                std::printf("FAIL %zu networks are loaded for a kind of layer, and prompts need 2\n", two.size()), _exit(1);
            for (u32 lane = 0; lane < 2; ++lane)
                for (u32 heavy = 0; heavy < 2; ++heavy) {
                    std::vector<std::shared_ptr<Host>> one{two[lane]};
                    for_rows[full][lane][heavy] = std::make_unique<Shared>(heavy ? "heavy" : "light", common, one, lane);
                }
        }
        for (auto &some : nets) {
            if (some.empty() && (is_long() || &some != &nets[LOOKS]))
                std::printf("FAIL a kind of layer has no network\n"), _exit(1);
            std::sort(some.begin(), some.end(), [](const auto &a, const auto &b) { return std::pair(a->tokens, a->slots) < std::pair(b->tokens, b->slots); });
        }
        // The drafter reads some of the layers' results where they are.
        const std::string own = is_long() ? "draft.long" : "draft";
        std::map<std::string, size_t> sizes, inside;
        FILE *plan = std::fopen((own + ".plan").c_str(), "r");
        char way[8], name[128];
        size_t from, bytes;
        while (plan && std::fscanf(plan, "%7s %127s %zu %zu", way, name, &from, &bytes) == 4)
            sizes[name] = std::max(sizes[name], from + bytes + 4096);
        if (!plan)
            std::printf("FAIL no %s.plan\n", own.c_str()), _exit(1);
        std::fclose(plan);
        for (const auto &[key, size] : sizes) {
            if (key.rfind("tap", 0) == 0) {
                buffers[key] = common.buffer, inside[key] = common.at.at("tap") + (key[3] - '0') * Shared::TAP_BYTES;
                held[key] = common.held + inside[key];
                continue;
            }
            Buffer *b = buffers[key] = new Buffer((size + 4095) / 4096 * 4096);
            char *p = held[key] = b->lock();
            std::memset(p, 0, b->size), clean(p, b->size);
        }
        drafter = Session::of(own + ".net"), drafter->bind((own + ".plan").c_str(), buffers, inside);
        ready.get_future().wait();
        for (u32 n = 0; n <= LAYERS; ++n) {
            const Arena &a = arenas[n];
            held["own" + std::to_string(n)] = a.held + a.own, held["kept" + std::to_string(n)] = a.held + a.kept;
            held["cache" + std::to_string(n)] = a.cache ? a.held_cache : a.held + a.own;
        }
        for (u32 k = 0; k < KINDS; ++k)
            for (auto &net : nets[k])
                for (u32 n = 0; n <= LAYERS; ++n)
                    if (net->is_host() && (kind(n) == k || (n == 1 && k == DELTA) || (kind(n) == ATTENTION && k == LOOKS))) // Prompts have experts for step 1 there too.
                        net->meet(n, arenas[n]);
        std::printf("the networks know all layers after %.1f s\n", (now() - start) / 1e6);
        for (const char *name : {"turns.old", "turns.new"}) // Most channels do not turn.
            for (size_t i = 0; i < (buffers[name]->size - 4096) / 2; ++i)
                at(name)[i] = 1;
        std::fill(at("cosine"), at("cosine") + MOST * WIDE, half(1));
        if (const char *path = std::getenv("FORCE"))
            force = std::fopen(path, "rb");
    }
    // The buffers of all layers with their constants, and room for experts.
    void furnish(u32 many, size_t floor, const u32 *hosts_of, int constants, double start) {
        // The smallest form is not used unless WARM says from which rank on. With it from rank 128 on, three of five replies about
        // formulas for pi went round in circles, and none of six without it, at the same speed.
        // The file with the first form may hold only the FINEST most used experts of a layer, and zeros for the rest.
        constexpr u32 FINEST = 48;
        const u32 most_used = std::min(FINEST, u32(setting("HOT", FINEST))), often_used = u32(setting("WARM", EXPERTS));
        // As many places as `many` and the phone's memory allow. A program that leaves less than `floor` MiB loses more than it
        // gains, because Android then swaps out its other memory, over and over. Loading a network takes twice its size for a
        // moment, so the experts come last.
        const auto arrange = [&](u32 count) {
            // With fewer places than this some of a layer's usual experts would get the smallest form, so first all layers have
            // that many, if there is room.
            const u32 least = forms > 1 && count >= often_used + 40 ? often_used + 40 : std::min(count, 64u);
            for (Layer &y : layers)
                y.places = least;
            for (size_t left = count < least ? 0 : size_t(std::min(count, EXPERTS) - least) * LAYERS / Layer::BANK; left; --left)
                layers[next_layer()].places += Layer::BANK;
            for (u32 l = 0; l < LAYERS; ++l) {
                Layer &y = layers[l];
                y.begins.clear(), y.scales.clear(), y.each = 0;
                y.fixed = forms == 1 ? 0 : std::min(forms == 2 ? most_used : often_used, y.places - std::min(y.places, 40u)); // Eight tokens may want so many others at once.
                // The form depends on the rank alone. When all that came from flash had the smallest one, a small share of the
                // phone's memory made texts worse, and not only slower: "crust" became "cr".
                for (u32 r = 0; r < EXPERTS; ++r) {
                    const u32 k = forms == 1 ? 0 : r < most_used ? 0 : forms == 3 && r < often_used ? 1 : forms - 1;
                    y.small[order[l * EXPERTS + r]] = k;
                    if (r >= y.fixed)
                        y.each = std::max(y.each, y.form[k].place);
                }
                size_t at = 0;
                for (u32 p = 0; p < y.places; ++p) { // An expert that stays needs only its own size, and saves 2% of its place.
                    const u32 e = order[l * EXPERTS + p];
                    y.begins.push_back(at), y.scales.push_back(at += p < y.fixed ? y.form[y.small[e]].size(e) : y.each);
                    at += Arena::SCALES;
                }
                y.bytes = at, y.first = y.places;
            }
            // What they take, in MiB: the buffers, 10.5 KB for each MB that a network is shown, and the networks for prompts.
            double bytes = 0, shown = 0;
            for (u32 n = 0; n <= LAYERS; ++n) {
                const double small = dense[n].bytes + (n == LAYERS ? 0 : KEPT_BYTES + (full(n) ? cache_bytes() : MIB)), large = n ? layers[n - 1].bytes : 0;
                bytes += small + large + (n < LAYERS && full(n) && is_long() ? blocks * BLOCK_BYTES : 0), shown += 10 * small + hosts_of[kind(n)] * (small + large);
            }
            return (bytes + 0.0105 * shown) / MIB + 200;
        };
        constexpr double NETWORKS = 1350; // MiB that those take which are loaded meanwhile.
        const double free_now = double(available()) - NETWORKS;
        many = std::min(many, u32(setting("MAIN", many))); // To try `grow`.
        double need = arrange(many);
        // MiB that Android frees when it has to, by moving other apps to swap. It was 1,500 to 2,200 with many apps in memory, and
        // next to nothing right after another run. So count on a part of what they have there, and let `grow` find the rest.
        const double GIVES = setting("GIVES", 0.4 * memory("AnonPages:"));
        while (free_now + GIVES < double(floor) + need && many > 64)
            need = arrange(many -= 4);
        std::printf("%.0f MiB available without the networks, %.0f for %u places a layer\n", free_now, need, many);
        at_once(LAYERS + 1, 6, [&](u32 n) {
            Layer *y = n ? &layers[n - 1] : nullptr;
            Arena &a = arenas[n];
            const size_t own = n == LAYERS ? 0 : full(n) ? cache_bytes() : MIB + 3 * 8192 * 2, kept = n == LAYERS ? 0 : KEPT_BYTES;
            const size_t held_bytes = y ? y->bytes : 0;
            if (available() < floor / 2 + ((held_bytes + dense[n].bytes + own) >> 20))
                std::printf("STOP at layer %u: %zu MiB available\n", n, available()), _exit(3);
            a.open(own, kept, dense[n].bytes, held_bytes, n < LAYERS && full(n) && is_long() ? blocks * BLOCK_BYTES : 0);
            a.index = a.own + SEEN_BYTES;
            for (size_t done = 0; done < dense[n].bytes;) {
                const ssize_t got = pread(constants, a.held + a.dense + done, dense[n].bytes - done, dense[n].at + done);
                if (got <= 0)
                    std::printf("FAIL cannot read the constants of step %u\n", n), _exit(1);
                done += got;
            }
            clean(a.held + a.dense, dense[n].bytes);
            if (!y)
                return;
            y->arena = &a;
            y->parts.assign(3 * (y->places + 1), Arena::nothing()), y->who.assign(y->places, -1), y->coming.reset(new std::atomic<int>[EXPERTS]());
        });
        close(constants);
        if (is_long()) {
            const int f = open("index.f16", O_RDONLY | O_CLOEXEC);
            constexpr size_t GAINS = 2 * Sights::SHORT * 2;
            gains.resize(LAYERS / 4 * GAINS / 2);
            for (u32 l = 3, k = 0; l < LAYERS; l += 4, ++k) {
                char *to = arenas[l].held + arenas[l].index;
                if (pread(f, to, INDEX_BYTES, k * (INDEX_BYTES + GAINS)) != ssize_t(INDEX_BYTES) || pread(f, &gains[k * GAINS / 2], GAINS, k * (INDEX_BYTES + GAINS) + INDEX_BYTES) != ssize_t(GAINS))
                    std::printf("FAIL no index.f16\n"), _exit(1);
                clean(to, INDEX_BYTES);
                sights[k].query_gain = &gains[k * GAINS / 2], sights[k].key_gain = sights[k].query_gain + Sights::SHORT;
            }
            close(f);
        }
        std::printf("constants of all layers in memory after %.1f s\n", (now() - start) / 1e6);
        for (u32 l = 0; l < LAYERS; ++l)
            for (u32 r = 0; r < EXPERTS; ++r)
                layers[l].worth[order[l * EXPERTS + r]] = 0.5f * (EXPERTS - r) / EXPERTS;
    }
    std::thread furnishing;
    std::promise<void> ready; // When all layers have their buffers.
    std::atomic<bool> searched{false}, hurry{false}; // Whether all networks are loaded, and whether somebody waits for `furnishing`.
    // The layer that gains most from the next eight places. The file names them one after another, beginning with 32 for all.
    u32 next_layer() const {
        u32 has[LAYERS];
        std::fill(has, has + LAYERS, 32);
        for (const u32 l : next_eight)
            if ((has[l] += 8) > layers[l].places)
                return l;
        return std::min_element(layers.begin(), layers.end(), [](const Layer &a, const Layer &b) { return a.places < b.places; }) - layers.begin(); // The file ends before a layer has all.
    }
    // Fill the empty places with the experts that chats use most. Returns how many came.
    size_t settle_in() {
        std::vector<std::array<u32, 3>> jobs;
        for (u32 l = 0; l < LAYERS; ++l)
            for (u32 r = 0, p = 0; r < EXPERTS; ++r) {
                const u32 e = order[l * EXPERTS + r];
                while (p < layers[l].places && layers[l].who[p] >= 0)
                    ++p;
                if (p < layers[l].places && layers[l].where[e] < 0)
                    place(l, e, p), jobs.push_back({l, e, p});
            }
        pool.run(jobs.size(), [&](u32 i) { fetch(jobs[i][0], jobs[i][1], jobs[i][2], 0, 1); });
        return jobs.size();
    }
    // Android moves apps that nobody uses to swap only while something wants memory, and gives up its copies of files first. So
    // use some until little is left and give it back, over and over, until `floor` MiB are free or that no longer helps. This
    // must be usual memory. The phone counts what a buffer held as free only a minute later.
    static bool press(size_t floor, double until) {
        constexpr size_t BLOCK = 32 * MIB;
        static const size_t LEFT = size_t(setting("LEFT", 450)); // Below about this much Android also closes what the user sees.
        for (u32 poor = 0; poor < 2 && now() < until;) {
            const size_t before = available();
            std::vector<char *> blocks;
            while (blocks.size() < 32 && available() > LEFT) {
                void *p = mmap(nullptr, BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED)
                    break;
                blocks.push_back(static_cast<char *>(p));
                for (size_t i = 0; i < BLOCK; i += 4096)
                    blocks.back()[i] = char(i >> 12) | 1;
            }
            for (char *p : blocks)
                munmap(p, BLOCK);
            const size_t after = available();
            ++pressed, poor = after < before + 16 ? poor + 1 : 0;
            if (std::getenv("MEMORY"))
                std::printf("  %zu blocks: %zu MiB available before, %zu after\n", blocks.size(), before, after);
            if (after >= floor)
                return true;
        }
        return false;
    }
    static inline u32 pressed = 0;
    // Take more places while the phone keeps `floor` MiB, at most `many` a layer on average, and fill them. Nobody can tell before
    // how much Android will free, and a guess either wastes memory or makes it swap out this program. The networks have not been
    // shown these places yet.
    void widen(u32 many, size_t floor, bool presses) {
        const double start = now();
        // To press for longer brings little, slows everything else down, and other apps soon want the memory back: once ten seconds
        // of it led to 930 MB that had to go again at once.
        const double until = start + setting("PRESS", 3) * 1e6;
        const u32 had = places() * LAYERS;
        for (u32 have = had; have + Layer::BANK <= std::min(many, EXPERTS) * LAYERS; have += Layer::BANK) {
            const u32 l = next_layer();
            Layer &y = layers[l];
            if (available() < floor + 8 && (!presses || hurry || !press(floor + 8, until)))
                break;
            Buffer *b = new Buffer(Layer::BANK * (y.each + Arena::SCALES));
            y.more.push_back(b->lock()), y.banks.push_back(b), grown.push_back(l), unseen.push_back({l, b});
            for (u32 k = 0; k < Layer::BANK; ++k)
                y.begins.push_back(k * (y.each + Arena::SCALES)), y.scales.push_back(y.begins.back() + y.each), y.who.push_back(-1);
            y.places += Layer::BANK;
            y.parts.resize(3 * (y.places + 1), Arena::nothing());
        }
        settle_in();
        std::printf("%zu places a layer, %zu of them added in %.1f s, asked %u times for more memory\n", places(), places() - had / LAYERS, (now() - start) / 1e6, pressed);
    }
    std::vector<std::pair<u32, Buffer *>> unseen; // What `widen` took, by layer, until the networks have been shown it.
    void show_new() {
        const auto hosts = [&](const auto &each) {
            for (auto &some : nets)
                for (auto &net : some)
                    if (net->is_host())
                        each(*net);
        };
        if (std::exchange(ran, true))
            hosts([](Shared &net) { net.blank(); });
        for (const auto &[l, b] : unseen)
            hosts([&, l = l, b = b](Shared &net) { net.meet_more(l + 1, b); });
        hosts([](Shared &net) { net.let_go(); }), unseen.clear();
    }
    // Only between texts. The states of the layers stay, but what one pass leaves for the next does not.
    void grow(u32 many, size_t floor) { aside.wait(), readers.wait(), widen(many, floor, false), show_new(); }
    // The end of the start.
    void settle_down() {
        const double start = now();
        hurry = true, furnishing.join();
        const double joined = now();
        show_new();
        // A network runs once for every buffer that it is shown, on whatever lies there. No text shall find what came of that.
        for (const char *name : {"r0", "r1", "r2", "x0", "x1", "x2", "share0", "share1", "share2", "score", "scores", "asked", "kept", "lately", "hidden", "tap"}) {
            const auto next = std::min_element(common.at.begin(), common.at.end(), [&](const auto &a, const auto &b) {
                const auto after = [&](size_t at) { return at > common.at.at(name) ? at : ~size_t(0); };
                return after(a.second) < after(b.second);
            });
            const size_t bytes = std::max(next->second, common.at.at(name)) - common.at.at(name);
            std::memset(common.held + common.at.at(name), 0, bytes), clean(common.held + common.at.at(name), bytes);
        }
        std::printf("waited %.1f s for the experts, and showed the networks more of them in %.1f s\n", (joined - start) / 1e6, (now() - joined) / 1e6);
    }
    bool ran = false; // Whether `show_new` was here before.
    std::vector<u32> grown; // The layers that `grow` gave places to, in that order.
    // Give the phone the last eight places that `grow` took, but none of layer `busy`. Only while the NPU runs no experts.
    // Returns the bytes, or 0 if there are none left.
    size_t shrink(u32 busy = LAYERS) {
        const auto last = std::find_if(grown.rbegin(), grown.rend(), [&](u32 l) { return l != busy; });
        if (last == grown.rend())
            return 0;
        const u32 l = *last;
        grown.erase(std::next(last).base());
        Layer &y = layers[l];
        const u32 left = y.places - Layer::BANK;
        for (u32 p = left; p < y.places; ++p) {
            while (y.coming[p]) // Still being read for a guess.
                if (!flash.help())
                    std::this_thread::yield();
            if (y.who[p] >= 0)
                y.where[y.who[p]] = -1;
        }
        y.places = left, y.who.resize(left), y.begins.resize(left), y.scales.resize(left);
        y.parts.resize(3 * (left + 1)), std::fill(y.parts.end() - 3, y.parts.end(), Arena::nothing());
        for (auto &some : nets)
            for (auto &net : some)
                if (net->is_host())
                    net->forget_last(l + 1);
        Buffer *b = y.banks.back();
        const size_t bytes = b->size;
        b->give_back(), delete b, y.banks.pop_back(), y.more.pop_back();
        return bytes;
    }
    // What other apps shall have, in MiB. An app that opens takes what it needs, and Android would rather close the home screen
    // than touch a buffer of this program. So look before every pass and between the layers of a prompt, and give back what is
    // missing. The next question takes it again if there is more than enough by then.
    std::atomic<size_t> for_others{0};
    u32 wished = 0; // Places a layer.
    void give_way(u32 most = 64, u32 busy = LAYERS) { // Eight places take 1 ms, and a reply shall not stand still.
        if (!for_others || grown.empty())
            return;
        size_t here = available(), bytes = 0;
        if (here >= for_others * 4 / 5)
            return;
        const double start = now();
        for (u32 i = 0; here < for_others && i < most && !grown.empty(); ++i)
            bytes += shrink(busy), here = i % 4 == 3 ? available() : here;
        std::printf("gave way: %zu MiB in %.1f ms, %zu available, %zu places a layer\n", bytes >> 20, (now() - start) / 1e3, available(), places());
    }
    void spread_out() {
        if (for_others && places() + 8 < wished && available() > for_others + 600)
            grow(wished, for_others + 100);
    }
    size_t places() const {
        size_t all = 0;
        for (const Layer &y : layers)
            all += y.places;
        return all / LAYERS;
    }
    // Whether the experts in memory are what the files hold, and where the last ones lie. For a run that failed.
    void inspect(Shared &net) {
        std::printf("  at token %u, chosen %u:", position, chosen_count);
        for (u32 k = 0; k < chosen_count; ++k)
            std::printf(" %u", chosen[k]);
        std::printf("\n  before it:");
        for (u32 k = 0; k < Shared::ran.size(); ++k)
            if (const auto &[one, step] = Shared::ran[(Shared::ran_at + k) % Shared::ran.size()]; one)
                std::printf(" %u %s,", step, one->name.c_str());
        std::printf("\n");
        const int constants = open("dense.bits", O_RDONLY | O_CLOEXEC);
        for (u32 n = 0; n <= LAYERS; ++n) {
            std::vector<char> right(dense[n].bytes);
            const bool read = pread(constants, right.data(), right.size(), dense[n].at) == ssize_t(right.size());
            const char *here = arenas[n].held + arenas[n].dense;
            const auto [a, b] = std::mismatch(right.begin(), right.end(), here);
            if (!read || a != right.end())
                std::printf("  the constants of step %u differ from byte %zu of %zu on\n", n, size_t(b - here), right.size());
        }
        for (u32 l = 0; l < LAYERS; ++l) {
            const Layer &y = layers[l];
            for (u32 p = 0; p < y.places; ++p) {
                const int e = y.who[p];
                if (e < 0 || y.coming[p])
                    continue;
                const Layer::Form &f = y.form[y.small[e]];
                const size_t size = f.size(e);
                char *page = nullptr;
                if (posix_memalign(reinterpret_cast<void **>(&page), 4096, 2 * MIB))
                    return;
                const bool read = pread(stores[y.small[e]].bits, page, (size + 4095) / 4096 * 4096, f.at + e * f.place) >= ssize_t(size);
                const char *here = y.held(p) + y.place_at(p);
                size_t wrong = 0, first = size;
                for (size_t i = 0; i < size; ++i)
                    if (here[i] != page[i])
                        ++wrong, first = std::min(first, i);
                if (!read || wrong || std::memcmp(y.held(p) + y.scales_at(p), scale_of(l, e), Arena::SCALES))
                    std::printf("  layer %u place %u of %u (%u stay) expert %d form %u: %zu of %zu bytes differ, the first at %zu\n", l, p, y.places, y.fixed, e, y.small[e], wrong, size, first);
                std::free(page);
            }
        }
        for (int i = 0; i < 3; ++i) {
            const int rc = NeuronExecution_compute(net.its_host()->session->go);
            std::printf("  again: error %d\n", rc);
        }
    }
    // Run every program once with experts of zeros, to see that its host can run it. A wrong address ends with error 5 after a
    // second. PROBE=N begins with the N-th.
    void probe() {
        int i = 0;
        for (const Kind k : {DELTA, ATTENTION, LOOKS})
            for (const auto &net : nets[k])
                if (++i > int(setting("PROBE", 0))) {
                    const u32 step = k == DELTA ? 2 : 3;
                    net->aim(step, DEEP);
                    for (u32 slot = 0; slot < net->slots; ++slot)
                        net->seat(slot, &layers[step - 1].parts[3 * layers[step - 1].places], 0, 0);
                    std::printf("probe %d %s in %s: ", i, net->name.c_str(), net->its_host()->name.c_str());
                    const double first = net->run();
                    std::printf("%.2f and %.2f ms\n", first / 1e3, net->run() / 1e3);
                }
        std::printf("all programs run\n");
    }
    // Forget the text, for a new one. The experts stay.
    void reset() {
        Shared::failed = [this](Shared &net) { inspect(net); };
        pieces = setting("PIECES", 4), largest = u32(setting("SIZES", SLOTS));
        TOP = std::clamp<u32>(setting("TOP", FULL_TOP), 1, FULL_TOP);
        ahead_most = forecaster ? u32(setting("AHEAD", 12)) : 0;
        later = setting("LATER", 0.3), fade = setting("FADE", 0.985);
        fixed = setting("FIXED", 13.5), each = setting("EACH", 1);
        aside.wait(), readers.wait(), looked = 0;
        for (u32 l = 0; l < LAYERS; ++l)
            if (char *own = at<char>("own" + std::to_string(l)); !full(l))
                std::memset(own, 0, MIB + 3 * 8192 * 2), clean(own, MIB + 3 * 8192 * 2);
        std::memset(at("past"), 0, 9 * 4 * H * 2), clean(at("past"), 9 * 4 * H * 2);
        for (std::atomic<bool> &u : updated)
            u = true;
        std::fill(at("empty"), at("empty") + SPAN, half(-1000)), clean(at("empty"), SPAN * 2);
        for (u32 k = 0; k < LAYERS / 4 && is_long(); ++k)
            sights[k].reset(PAST), seen[k].reset(PAST, {SMALLER, PLACES});
        half *masked = at("masked");
        for (u32 r = 0; r < PAIR * EACH * ROWS; ++r)
            for (u32 t = 0; t < MEMORY + 2 * ROWS; ++t)
                masked[r * (MEMORY + 2 * ROWS) + t] = t >= MEMORY + ROWS ? 0 : -1000;
        clean(masked, PAIR * EACH * ROWS * (MEMORY + 2 * ROWS) * 2);
        position = learnt = 0, noted = 0, said.clear(), said_rows.clear(), std::fill(is_said.begin(), is_said.end(), 0);
    }
    // Decide that expert `e` lies in place `p` of layer `l`.
    void place(u32 l, u32 e, u32 p) {
        Layer &y = layers[l];
        if (y.who[p] >= 0)
            y.where[y.who[p]] = -1;
        y.who[p] = e, y.where[e] = p;
        const Layer::Form &f = y.form[y.small[e]];
        for (u32 j = 0; j < 3; ++j) {
            Loads::Part &part = y.parts[3 * p + j];
            for (u32 k = 0; k < 9; ++k)
                part.stream[k] = y.place_at(p) / 32 + f.start[e * 27 + 9 * j + k];
            std::memcpy(part.table, f.table + 6 * j, sizeof part.table), part.escape = 0;
        }
    }
    // Read one of `many` pieces of an expert.
    void fetch(u32 l, u32 e, u32 p, u32 piece, u32 many) {
        const Layer &y = layers[l];
        thread_local char *copy = [] {
            void *q = nullptr;
            return posix_memalign(&q, 4096, 2 * MIB) ? nullptr : static_cast<char *>(q);
        }();
        // The buffer's pages cannot take a direct read, so go through a copy.
        const Layer::Form &f = y.form[y.small[e]];
        const size_t all = f.size(e), each = (all / many + 4095) / 4096 * 4096, from = piece * each, size = std::min(each, all - std::min(all, from));
        if (size && pread(stores[y.small[e]].bits, copy, (size + 4095) / 4096 * 4096, f.at + e * f.place + from) < ssize_t(size))
            std::printf("FAIL cannot read expert %u of layer %u\n", e, l), _exit(1);
        char *to = y.held(p) + y.place_at(p) + from;
        std::memcpy(to, copy, size), clean(to, size);
        if (!piece)
            to = y.held(p) + y.scales_at(p), std::memcpy(to, scale_of(l, e), Arena::SCALES), clean(to, Arena::SCALES);
    }

    // The `many` best of 256 scores, best first.
    template <class T> static void best_of(const T *score, u32 many, u32 *best, float *top) {
        std::fill(top, top + many, -INFINITY);
        for (u32 e = 0; e < EXPERTS; ++e) {
            const float s = score[e];
            if (s <= top[many - 1])
                continue;
            u32 k = many - 1;
            for (; k > 0 && s > top[k - 1]; --k)
                top[k] = top[k - 1], best[k] = best[k - 1];
            top[k] = s, best[k] = e;
        }
    }
    // Make room for an expert of layer `l` in place of the least useful one that `safe` does not name. Returns the place.
    template <class F> u32 room(u32 l, u32 e, F safe) {
        const Layer &y = layers[l];
        for (;;) {
            u32 worst = y.places;
            bool arriving = false;
            for (u32 p = y.fixed; p < y.places; ++p)
                if (y.who[p] < 0)
                    return place(l, e, p), p;
            for (u32 p = y.fixed; p < y.places; ++p) {
                if (safe(y.who[p]))
                    continue;
                if (y.coming[p])
                    arriving = true;
                else if (worst == y.places || y.worth[y.who[p]] < y.worth[y.who[worst]])
                    worst = p;
            }
            if (worst < y.places)
                return place(l, e, worst), worst;
            if (!arriving)
                std::printf("FAIL no room in layer %u\n", l), _exit(1);
            if (!flash.help()) // With few places all others may still be on their way, for a guess that was wrong.
                std::this_thread::yield();
        }
    }
    // Find the best experts of each token and read those that are missing. Returns the network of the next step with their
    // addresses in it. If the tokens want more experts than any network takes, or than have a place, the last ones are given up.
    Shared &choose(u32 l, u32 &tokens, u32 width) {
        const double start = now();
        Layer &y = layers[l];
        const auto &some = nets[kind(l + 1)];
        u32 room_for = 0;
        for (const auto &net : some)
            if (net->tokens >= width && may_use(*net))
                room_for = std::max(room_for, net->slots);
        static const half *score = at("score");
        static half *given = at("given");
        clean(score, tokens * EXPERTS * 2);
        u32 *who = chosen, &count = chosen_count;
        count = 0;
        float counts[SLOTS + FULL_TOP], much = 1; // What each is worth. A later token is a guess that may be wrong.
        half part[SLOTS + FULL_TOP][MOST] = {};
        for (u32 t = 0; t < tokens; ++t) {
            float top[FULL_TOP];
            u32 best[FULL_TOP];
            best_of(score + t * EXPERTS, TOP, best, top);
            float share[FULL_TOP], sum = 0;
            for (u32 k = 0; k < TOP; ++k)
                sum += share[k] = std::exp(top[k] - top[0]);
            const u32 before = count;
            for (u32 k = 0; k < TOP; ++k) {
                const u32 i = std::find(who, who + count, best[k]) - who;
                if (i == count)
                    counts[count] = much, who[count++] = best[k];
                part[i][t] = share[k] / sum;
            }
            u32 loose = 0; // Those that need one of the places that change.
            for (u32 i = 0; i < count; ++i)
                loose += y.where[who[i]] < 0 || u32(y.where[who[i]]) >= y.fixed;
            if (count > room_for || (t && loose > y.places - y.fixed)) {
                for (u32 i = 0; i < SLOTS + FULL_TOP; ++i)
                    part[i][t] = 0;
                tokens = t, count = before;
                break;
            }
            much *= later;
        }
        for (float &w : y.worth)
            w *= fade;
        const auto wanted = [&](int e) { return std::find(who, who + count, u32(e)) != who + count; };
        if (ahead_most)
            for (const u32 e : flash.decide(l, wanted)) { // Nothing was read yet, so the place still holds what it held.
                const u32 p = y.where[e];
                y.coming[p] = 0, y.guessed[e] = 0, ++dropped;
                if (const int old = y.was[e]; old >= 0 && y.where[old] < 0)
                    place(l, old, p);
                else
                    y.who[p] = -1, y.where[e] = -1;
            }
        u32 missing = 0;
        for (u32 k = 0; k < count; ++k) {
            y.worth[who[k]] += counts[k];
            if (y.guessed[who[k]] && y.where[who[k]] >= 0)
                ++useful, in_time += !y.coming[y.where[who[k]]];
            y.guessed[who[k]] = 0;
            if (y.where[who[k]] >= 0)
                continue;
            const u32 p = room(l, who[k], wanted);
            y.coming[p] = pieces, ++missing, flash.add(l, who[k], p, pieces);
        }
        Shared *net = nullptr;
        for (const auto &one : some)
            if (one->tokens >= width && one->slots >= count && may_use(*one) && (!net || std::pair(one->tokens, one->slots) < std::pair(net->tokens, net->slots)))
                net = one.get();
        net->aim(l + 1, std::find(TAPPED, TAPPED + DEEP, l + 1) - TAPPED);
        for (u32 k = 0; k < net->slots; ++k) { // The slots that nobody needs get the expert of zeros.
            const u32 p = k < count ? u32(y.where[who[k]]) : y.places;
            net->seat(k, &y.parts[3 * p], k < count ? y.scales_at(p) : 0, y.bank_of(p));
            std::memcpy(given + 128 * k, part[k], sizeof part[k]); // Zero for the others.
            flush(given + 128 * k, sizeof part[k]);
        }
        settle();
        slots_used += count, slots_there += net->slots, missed += missing, choosing += now() - start;
        return *net;
    }
    // While the NPU works on the next step, guess from the residual in the middle of layer `l - 1` which experts layer `l` will
    // want, and read those that are missing. See ahead.py.
    u32 ahead_most = 0; // A layer. None without the file.
    double early = 0, useful = 0, in_time = 0, dropped = 0, forecasting = 0;
    const char *forecaster = nullptr; // What ahead.py wrote: four numbers a channel for each layer, every router in INT8, and its scales.
    static constexpr size_t MIXES = size_t(LAYERS) * 4 * H * 4, GATES = size_t(LAYERS) * EXPERTS * H;
    void forecast(u32 l, u32 tokens) {
        const double start = now();
        Layer &y = layers[l];
        const half *r = at((l - 1) % 2 ? "r1" : "r0");
        clean(r, tokens * 4 * H * 2);
        const float *mix = reinterpret_cast<const float *>(forecaster) + l * 4 * H;
        const int8_t *gate = reinterpret_cast<const int8_t *>(forecaster + MIXES) + size_t(l) * EXPERTS * H;
        const float *scale = reinterpret_cast<const float *>(forecaster + MIXES + GATES) + l * EXPERTS;
        alignas(64) static int8_t q[MOST][H];
        for (u32 t = 0; t < tokens; ++t) {
            alignas(64) float x[H] = {};
            for (u32 s = 0; s < 4; ++s) {
                const half *a = r + (t * 4 + s) * H;
                float32x4_t sum[2] = {};
                for (u32 i = 0; i < H; i += 8) {
                    const float16x8_t v = vld1q_f16(a + i);
                    sum[0] = vfmlalq_low_f16(sum[0], v, v), sum[1] = vfmlalq_high_f16(sum[1], v, v);
                }
                const float unit = 1 / std::sqrt((vaddvq_f32(sum[0]) + vaddvq_f32(sum[1])) / H + 1e-6f), *c = mix + s * H;
                for (u32 i = 0; i < H; ++i)
                    x[i] += float(a[i]) * unit * c[i];
            }
            float32x4_t top = vdupq_n_f32(1e-6f);
            for (u32 i = 0; i < H; i += 4)
                top = vmaxq_f32(top, vabsq_f32(vld1q_f32(x + i)));
            const float unit = 127 / vmaxvq_f32(top);
            for (u32 i = 0; i < H; i += 8) {
                const int16x8_t both = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), unit))), vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), unit))));
                vst1_s8(q[t] + i, vqmovn_s16(both));
            }
        }
        static float score[MOST][EXPERTS];
        for (u32 e = 0; e < EXPERTS; ++e)
            for (u32 t = 0; t < tokens; ++t) {
                int32x4_t sum[4] = {};
                for (u32 i = 0; i < H; i += 64)
                    for (u32 j = 0; j < 4; ++j)
                        sum[j] = vdotq_s32(sum[j], vld1q_s8(gate + e * H + i + 16 * j), vld1q_s8(q[t] + i + 16 * j));
                score[t][e] = float(vaddvq_s32(vaddq_s32(vaddq_s32(sum[0], sum[1]), vaddq_s32(sum[2], sum[3])))) * scale[e];
            }
        // An expert that is among the best twelve of a token keeps its place. The best eight that are missing are read.
        constexpr u32 GUARD = 12;
        float sure[EXPERTS] = {}, trust = 1;
        bool likely[EXPERTS] = {};
        for (u32 t = 0; t < tokens; ++t, trust *= 0.8f) {
            float top[GUARD];
            u32 best[GUARD];
            best_of(score[t], GUARD, best, top);
            for (u32 k = 0; k < GUARD; ++k)
                sure[best[k]] += trust * (1 - k / float(GUARD + 2)), likely[best[k]] |= k < FULL_TOP;
        }
        std::vector<u32> some;
        for (u32 e = 0; e < EXPERTS; ++e)
            if (likely[e] && y.where[e] < 0)
                some.push_back(e);
        std::sort(some.begin(), some.end(), [&](u32 a, u32 b) { return sure[a] > sure[b]; });
        some.resize(std::min<size_t>(some.size(), ahead_most));
        for (const u32 e : some) {
            u32 worst = y.places;
            for (u32 p = y.fixed; p < y.places; ++p) {
                if (y.coming[p] || (y.who[p] >= 0 && sure[y.who[p]] > 0))
                    continue;
                if (y.who[p] < 0) {
                    worst = p;
                    break;
                }
                if (worst == y.places || y.worth[y.who[p]] < y.worth[y.who[worst]])
                    worst = p;
            }
            if (worst == y.places)
                break;
            y.was[e] = y.who[worst], y.guessed[e] = 1;
            place(l, e, worst), y.coming[worst] = pieces, ++early, flash.guess(l, e, worst, pieces);
        }
        forecasting += now() - start;
    }
    // Wait until all of them have come from flash.
    void complete(u32 l) {
        const double start = now();
        const Layer &y = layers[l];
        bool late = false;
        for (u32 k = 0; k < chosen_count; ++k)
            for (const auto &c = y.coming[y.where[chosen[k]]]; c; late = true)
                if (!flash.help())
                    std::this_thread::yield();
        layers_late += late, reading += now() - start;
    }
    u32 chosen[SLOTS + FULL_TOP], chosen_count = 0; // The experts of the next step.

    // The scores are in memory 0.04 ms before the driver says that a run is over. So another thread waits for them there and
    // chooses the experts of the next step meanwhile. Before the run every score gets a value that no network gives.
    struct {
        u32 layer, width, *tokens;
        Shared *net;
    } asked{};
    enum Phase { IDLE, ASKED, CHOSEN };
    std::atomic<int> phase{IDLE};
    std::atomic<bool> over{false};
    void foresee(u32 l, u32 &tokens, u32 many) {
        auto *score = at<uint16_t>("score");
        std::fill(score, score + tokens * EXPERTS, 0x7FFF), clean(score, tokens * EXPERTS * 2);
        asked = {l, many, &tokens, nullptr}, over = false, phase = ASKED, phase.notify_one();
    }
    Shared &foreseen() {
        over = true;
        while (phase != CHOSEN)
            ;
        phase = IDLE;
        return *asked.net;
    }
    void watch() {
        for (;;) {
            phase.wait(IDLE), phase.wait(CHOSEN);
            if (phase != ASKED)
                continue;
            const auto *score = at<uint16_t>("score");
            const u32 count = *asked.tokens * EXPERTS;
            const auto missing = [&](const uint16_t *from, u32 n) {
                clean(from, n * 2);
                uint16x8_t any = vdupq_n_u16(0);
                for (u32 i = 0; i < n; i += 8)
                    any = vorrq_u16(any, vceqq_u16(vld1q_u16(from + i), vdupq_n_u16(0x7FFF)));
                return vmaxvq_u16(any) != 0;
            };
            while (!over && (missing(score + count - 32, 32) || missing(score, count)))
                ;
            const u32 next = asked.layer + 1, those = ahead_most && next < LAYERS ? *asked.tokens : 0;
            asked.net = &choose(asked.layer, *asked.tokens, asked.width);
            const u32 left = std::min(those, *asked.tokens);
            while (left && !over) // The scores come before the driver returns, and the residual may be later.
                ;
            phase = CHOSEN;
            if (left)
                forecast(next, left);
        }
    }

    // The embedding of a word.
    void word(int id, half *to) const {
        int8_t read[H], read_finer[H] = {};
        const int8_t *q = read, *fine = read_finer;
        if (const int i = often_at[id]; i >= 0) {
            q = &often[size_t(i) * H];
            if (often_finer_at[i] >= 0)
                fine = &often_finer[size_t(often_finer_at[i]) * H];
        } else if (pread(words, read, H, off_t(id) * H) != H || (finer_at[id] >= 0 && pread(finer, read_finer, H, WORDS * 4 + off_t(finer_at[id]) * H) != H))
            std::printf("FAIL cannot read word %d\n", id), _exit(1);
        const float scale = word_scales[id];
        for (u32 i = 0; i < H; ++i)
            to[i] = (float(q[i]) + float(fine[i]) * (1 / 254.f)) * scale;
    }
    // Have the flash bring a word that may come next, if it is not in memory.
    void expect(int id) const {
        if (often_at[id] >= 0)
            return;
        posix_fadvise(words, off_t(id) * H, H, POSIX_FADV_WILLNEED);
        if (finer_at[id] >= 0)
            posix_fadvise(finer, WORDS * 4 + off_t(finer_at[id]) * H, H, POSIX_FADV_WILLNEED);
    }
    // The embedding of token `t` of this pass.
    void embed(u32 t, int id) {
        if (row_of[t] == id)
            return;
        row_of[t] = id;
        if (often_at[id] >= 0)
            return word(id, row[t]);
        const auto [at, fresh] = seldom.try_emplace(id);
        if (fresh)
            word(id, at->second.data());
        std::memcpy(row[t], at->second.data(), sizeof row[t]);
    }
    // Start reading the n-grams of the next pass's tokens, up to number `tokens`. The first is known before the guesses.
    void look(u32 tokens) {
        if (tokens <= looked)
            return;
        const u32 first = looked;
        half *g = at("words");
        const std::vector<int> now_text(text.begin(), text.begin() + position + tokens);
        readers.start(16 * (tokens - first), [=, this](u32 i) {
            const u32 t = first + i / 16;
            grams.part(now_text, position + t, i % 16, g + (t * 16 + i % 16) * DIM);
        });
        looked = tokens;
    }
    // Everything the networks need for `tokens` new tokens, which start at `position` in `text`.
    void prepare(u32 tokens) {
        const double start = now();
        half *r = at("r1");
        look(tokens);
        // Rows without a token repeat the first one. What the last pass left there would grow with every pass, up to infinity,
        // and zero times infinity spoils the other rows.
        for (u32 t = 0; t < MOST; ++t) {
            if (t < tokens)
                embed(t, text[position + t]);
            for (u32 k = 0; k < 4; ++k)
                std::memcpy(r + (t * 4 + k) * H, row[t < tokens ? t : 0], H * 2);
        }
        clean(r, MOST * 4 * H * 2);
        half *c = at("cosine"), *s = at("sine");
        static const auto speed = [] {
            std::array<double, 32> a;
            for (u32 i = 0; i < 32; ++i)
                a[i] = std::pow(1e7, -double(i) / 32);
            return a;
        }();
        for (u32 t = 0; t < MOST; ++t) {
            half *cosine = c + t * WIDE, *sine = s + t * WIDE;
            for (u32 i = 0; i < 32; ++i) {
                const double angle = (position + t) * speed[i];
                cosine[i] = cosine[i + 32] = std::cos(angle), sine[i] = sine[i + 32] = std::sin(angle);
            }
        }
        flush(c, MOST * WIDE * 2), clean(s, MOST * WIDE * 2);
        looking += now() - start;
    }
    // Run all layers. Returns the best word after each of the tokens, unless nobody wants to know them. `tokens` gets less if
    // some had to be given up.
    // With SIZES=N, only networks with up to N slots serve the many layers, to see what the larger ones are worth.
    u32 largest = SLOTS;
    bool may_use(const Shared &net) const { return net.slots <= largest || (net.name[0] != 'd' && net.name[0] != 'a'); }
    u32 rows_of[LAYERS + 1] = {}; // How many tokens the network of each step of the last pass has room for. The first two steps have fewer networks.
    u32 widest() const { return nets[DELTA].back()->tokens; }
    std::array<int, MOST> pass(u32 &tokens, bool score = true) {
        prepare(tokens);
        u32 width = MOST;
        for (const auto &net : nets[DELTA])
            if (net->tokens >= tokens && may_use(*net))
                width = std::min(width, net->tokens);
        const bool watched = watcher && !trace;
        for (u32 n = 0; n < LAYERS; ++n) {
            Shared *net = nullptr;
            if (n)
                net = watched ? &foreseen() : &choose(n - 1, tokens, width), complete(n - 1);
            else
                net = std::find_if(nets[FIRST].begin(), nets[FIRST].end(), [&](const auto &one) { return one->tokens >= width; })->get(), net->aim(0, DEEP);
            rows_of[n] = net->tokens;
            const double start = now();
            const bool halves = full(n) && is_long();
            if (n == 1)
                readers.wait(), clean(at("words"), tokens * H * 2), looked = 0;
            while (!updated[n])
                std::this_thread::yield();
            waiting += now() - start;
            if (watched && !halves)
                foresee(n, tokens, n + 1 < LAYERS ? width : 1);
            const double took = net->run();
            running += took, kinds[kind(n)] += took;
            if (halves) {
                Shared &rest = look_around(n / 4, tokens, net->tokens);
                rest.aim(n, DEEP);
                if (watched)
                    foresee(n, tokens, n + 1 < LAYERS ? width : 1);
                const double more = rest.run();
                running += more, kinds[LOOKS] += more;
            }
            if (trace) {
                half *r = at(n % 2 ? "r1" : "r0");
                clean(r, net->tokens * 4 * H * 2);
                if (force)
                    std::fwrite(r, 2, tokens * 4 * H, trace);
                for (u32 t = 0; t < tokens && !force; ++t) // The same tokens as prompt.h saves.
                    if ((position + t) % 16 == 15 || position + t + 1 == text.size())
                        std::fwrite(r + t * 4 * H, 2, 4 * H, trace);
                if (force && std::fread(r, 2, tokens * 4 * H, force) == tokens * 4 * H)
                    clean(r, tokens * 4 * H * 2);
            }
        }
        Shared *net = watched ? &foreseen() : nullptr;
        return score ? last(tokens, net) : std::array<int, MOST>{};
    }
    // Choose what the pass's tokens look at in attention layer number `k`, bring it to where the network sees it, and return
    // the network that sees enough.
    Shared &look_around(u32 k, u32 tokens, u32 rows) {
        const double start = now();
        half *mine = &short_ones[k * MOST * INDEX_ROWS];
        const half *from = at("asked");
        clean(from, tokens * INDEX_ROWS * 2), std::memcpy(mine, from, tokens * INDEX_ROWS * 2);
        const u32 places = seen[k].choose(sights[k], mine, tokens, rows, at("mask"));
        clean(at("mask"), rows * (places + (rows + 7) / 8 * 8) * 2);
        const auto &fresh = seen[k].fresh;
        char *own = at<char>("own" + std::to_string(4 * k + 3));
        const char *all = at<char>("cache" + std::to_string(4 * k + 3));
        const auto bring = [&](u32 i) {
            const auto [group, slot] = fresh[i];
            for (u32 line = 0; line < 2 * PAIR; ++line) {
                char *to = own + (size_t(line) * PLACES + slot * Places::GROUP) * LINE;
                std::memcpy(to, all + cached(line, group * Places::GROUP), Places::GROUP * LINE), flush(to, Places::GROUP * LINE);
            }
        };
        if (fresh.size() > 100)
            pool.run((fresh.size() + 31) / 32, [&](u32 job) {
                for (u32 i = job * 32; i < std::min<size_t>(fresh.size(), job * 32 + 32); ++i)
                    bring(i);
                settle();
            });
        else
            for (u32 i = 0; i < fresh.size(); ++i)
                bring(i);
        settle(), moved += fresh.size();
        Shared *best = nullptr;
        for (const auto &net : nets[LOOKS])
            if (net->tokens == rows && net->name.ends_with(".more") == (places == PLACES))
                best = net.get();
        if (!best)
            std::printf("FAIL no network looks at %u places for %u tokens\n", places, rows), _exit(1);
        sighting += now() - start;
        return *best;
    }
    bool watcher = false;
    // The experts of the last layer and the scores of all words.
    std::array<int, MOST> last(u32 &tokens, Shared *foreseen = nullptr) {
        Shared &net = foreseen ? *foreseen : choose(LAYERS - 1, tokens, 1);
        complete(LAYERS - 1);
        ready_to_pick(tokens, net.tokens);
        const double took = net.run();
        running += took, kinds[LAST] += took;
        const double start = now();
        scored = true, pickers.finish();
        std::array<int, MOST> best{};
        for (u32 t = 0; t < tokens; ++t) {
            const u32 k = std::max_element(top + t * SLICES, top + (t + 1) * SLICES) - top - t * SLICES;
            const half *line = at("scores") + (k * net.tokens + t) * (WORDS / SLICES);
            best[t] = k * (WORDS / SLICES) + (std::find(line, line + WORDS / SLICES, half(top[t * SLICES + k])) - line);
        }
        for (u32 t = 0; t < tokens && taste.draws(); ++t) {
            Chances &all = likely[t];
            all.clear();
            for (u32 k = 0; k < SLICES; ++k)
                all.insert(all.end(), near[t * SLICES + k].begin(), near[t * SLICES + k].end());
            if (all.size() > Taste::MANY)
                std::nth_element(all.begin(), all.begin() + Taste::MANY, all.end(), [](const Likely &a, const Likely &b) { return a.p > b.p; }), all.resize(Taste::MANY);
            if (taste.again) { // Also the guesses before this one count as said.
                const auto to = text.begin() + std::min<size_t>(position + t + 1, text.size()), from = std::min(text.begin() + std::min(reply_from, text.size()), to);
                for (Likely &w : all)
                    if (std::find(from, to, w.id) != to)
                        w.p -= taste.again;
            }
            to_chances(all, taste);
        }
        picking += now() - start;
        return best;
    }
    // How the next words are drawn, and from what: for each token of the last pass the words that may follow it.
    Taste taste;
    Dice dice;
    std::array<Chances, MOST> likely;
    size_t reply_from = 0; // Where in the text the reply begins.
    // The word after token `t` of the last pass, if `best` has the best score.
    int word(u32 t, int best) { return taste.draws() ? dice.draw(likely[t]) : best; }
    // Put the last pass's words into `best`, up to the first one that is not the guess for it. Returns how many guesses passed.
    // `rule` has the last word, see form.h.
    template <class F> u32 passed(std::array<int, MOST> &best, const std::vector<int> &guess, F rule) {
        for (u32 t = 0;; ++t)
            if (best[t] = rule(t, word(t, best[t])); t == guess.size() || best[t] != guess[t])
                return t;
    }
    // Let threads find the best score in each slice as soon as the last network is done. Waking them only
    // then would take longer than the work.
    float top[MOST * SLICES];
    Chances near[MOST * SLICES]; // The best of each slice, if the word is to be drawn.
    std::atomic<bool> scored{false};
    void ready_to_pick(u32 tokens, u32 rows) {
        scored = false;
        const double from = now() + 3800; // The network takes more than 4 ms.
        pickers.start(tokens * SLICES, [=, this](u32 j) {
            if (const double left = from - now(); left > 0 && !scored)
                usleep(left);
            while (!scored)
                ;
            constexpr u32 SIZE = WORDS / SLICES;
            const half *line = at("scores") + (j % SLICES * rows + j / SLICES) * SIZE;
            clean(line, SIZE * 2);
            float16x8_t m[4] = {vld1q_f16(line), vld1q_f16(line), vld1q_f16(line), vld1q_f16(line)};
            static_assert(SIZE % 32 == 0);
            if (taste.draws()) {
                float tops[SIZE / 32], sorted[SIZE / 32];
                for (u32 i = 0; i < SIZE; i += 32) {
                    float16x8_t b = vld1q_f16(line + i);
                    for (u32 k = 1; k < 4; ++k)
                        b = vmaxq_f16(b, vld1q_f16(line + i + 8 * k));
                    sorted[i / 32] = tops[i / 32] = vmaxvq_f16(b);
                }
                // The MANY best are among those that reach the MANYth of the blocks' largest values.
                std::nth_element(sorted, sorted + Taste::MANY - 1, sorted + SIZE / 32, std::greater<float>());
                const float least = sorted[Taste::MANY - 1];
                near[j].clear(), top[j] = *std::max_element(tops, tops + SIZE / 32);
                for (u32 i = 0; i < SIZE; ++i)
                    if (i % 32 == 0 && tops[i / 32] < least)
                        i += 31;
                    else if (float(line[i]) >= least)
                        near[j].push_back({int(j % SLICES * SIZE + i), float(line[i])});
                return;
            }
            for (u32 i = 0; i < SIZE; i += 32)
                for (u32 k = 0; k < 4; ++k)
                    m[k] = vmaxq_f16(m[k], vld1q_f16(line + i + 8 * k));
            top[j] = vmaxvq_f16(vmaxq_f16(vmaxq_f16(m[0], m[1]), vmaxq_f16(m[2], m[3])));
        });
    }
    // Keep what `tokens` of the last pass's tokens leave behind. The states follow while the NPU goes on.
    void keep(u32 tokens) {
        const u32 from = position;
        for (std::atomic<bool> &u : updated)
            u = false;
        aside.start(LAYERS, [=, this](u32 l) {
            // Rows of a few values are padded to eight bytes, and a table of such rows to 16.
            const u32 rows = rows_of[l], padded = (rows + 3) / 4 * 4, table = (rows * padded + 7) / 8 * 8;
            const std::string name = std::to_string(l);
            char *to = at<char>("own" + name), *kept = at<char>("kept" + name);
            if (full(l)) {
                char *all = at<char>("cache" + name);
                clean(kept, 65536);
                for (u32 k = 0; k < 2 * PAIR; ++k) {
                    if (!is_long()) {
                        char *line = all + cached(k, from);
                        std::memcpy(line, kept + k * 16384, tokens * LINE), flush(line, tokens * LINE);
                        continue;
                    }
                    for (u32 t = 0; t < tokens; ++t) { // Also to where the network sees the rest of the group.
                        const int slot = seen[l / 4].slot_of[(from + t) / Places::GROUP];
                        std::memcpy(all + cached(k, from + t), kept + k * 16384 + t * LINE, LINE), flush(all + cached(k, from + t), LINE);
                        if (char *line = to + (size_t(k) * PLACES + slot * int(Places::GROUP) + (from + t) % Places::GROUP) * LINE; slot >= 0)
                            std::memcpy(line, kept + k * 16384 + t * LINE, LINE), flush(line, LINE);
                    }
                }
                settle();
                if (is_long())
                    sights[l / 4].commit(&short_ones[l / 4 * MOST * INDEX_ROWS], tokens);
            } else {
                clean(kept, KEPT_BYTES);
                auto *update = reinterpret_cast<half *>(kept + UPDATE);
                const auto *key = reinterpret_cast<half *>(kept + KEYS_AT), *rate = reinterpret_cast<half *>(kept + RATE),
                           *back = reinterpret_cast<half *>(kept + BACK);
                for (u32 h = 0; h < VALUES; ++h) {
                    // Every update still lacks what the ones before it change.
                    half right[MOST * DIM];
                    std::memcpy(right, update + h * rows * DIM, rows * DIM * 2);
                    for (u32 t = 1; t < tokens; ++t)
                        for (u32 s = 0; s < t; ++s)
                            for (u32 i = 0; i < DIM; ++i)
                                right[t * DIM + i] -= back[h * table + t * padded + s] * right[s * DIM + i];
                    advance(reinterpret_cast<half *>(to) + h * DIM * DIM, right, key + h * rows * DIM, rate + h * padded, tokens);
                }
                clean(to, VALUES * DIM * DIM * 2);
                // The convolution's last three inputs, from those before and the pass's own.
                constexpr size_t ROW = 8192 * 2;
                char lined[(3 + MOST) * ROW];
                std::memcpy(lined, to + MIB, 3 * ROW), std::memcpy(lined + 3 * ROW, kept, tokens * ROW);
                std::memcpy(to + MIB, lined + tokens * ROW, 3 * ROW), clean(to + MIB, 3 * ROW);
            }
            updated[l] = true;
        });
        constexpr size_t ROW = 4 * H * 2;
        char *past = at<char>("past"), *lately = at<char>("lately");
        clean(lately, tokens * ROW);
        std::memmove(past, past + tokens * ROW, (9 - tokens) * ROW), std::memcpy(past + (9 - tokens) * ROW, lately, tokens * ROW);
        clean(past, 9 * ROW);
        if (half *empty = at("empty") + position; !is_long())
            std::memset(empty, 0, tokens * 2), clean(empty, tokens * 2);
        position += tokens;
    }

    // Get the rows of new words of the text, up to `end`, that the drafter's network does not score.
    void note(size_t end) {
        const size_t before_these = said.size();
        for (; noted < end; ++noted)
            if (const int id = text[noted]; listed_at[id] < 0 && !is_said[id])
                is_said[id] = 1, said.push_back(id);
        const u32 fresh = said.size() - before_these;
        if (!fresh)
            return;
        said_rows.resize(said.size() * H);
        pool.run(fresh, [&](u32 k) {
            const size_t i = before_these + k;
            if (pread(said_file, &said_rows[i * H], H, off_t(said_row[said[i]]) * H) != H)
                std::printf("FAIL cannot read word %d\n", said[i]), _exit(1);
        });
    }
    // The scores of the words said so far, from the drafter's result for one place.
    void score_said(const half *thought, std::vector<float> &score) const {
        float most = 1e-6f;
        for (u32 i = 0; i < H; i += 8)
            most = std::max(most, float(vmaxvq_f16(vabsq_f16(vld1q_f16(thought + i)))));
        alignas(64) int8_t q[H];
        for (u32 i = 0; i < H; ++i)
            q[i] = int8_t(std::lrintf(float(thought[i]) * 127 / most));
        score.resize(said.size());
        for (size_t k = 0; k < said.size(); ++k) {
            const int8_t *w = &said_rows[k * H];
            int32x4_t sum[4] = {};
            for (u32 i = 0; i < H; i += 64)
                for (u32 j = 0; j < 4; ++j)
                    sum[j] = vdotq_s32(sum[j], vld1q_s8(q + i + 16 * j), vld1q_s8(w + i + 16 * j));
            const int all = vaddvq_s32(vaddq_s32(vaddq_s32(sum[0], sum[1]), vaddq_s32(sum[2], sum[3])));
            const int row = said_row[said[k]];
            score[k] = float(all) * most / 127 * said_scale[row] + said_bias[row];
        }
    }

    // Teach the drafter the last pass's first `tokens` tokens, and let it guess what follows the word at `position`.
    std::vector<int> draft(u32 tokens, u32 most) {
        const double start = now();
        const int anchor = text[position];
        look(std::min<u32>(ROWS, text.size() - position));
        embed(0, anchor);
        embedding += now() - start;
        const int8_t *first_row = before + size_t(anchor) * RANK;
        half *a = at("anchor"), *masked = at("masked");
        for (u32 i = 0; i < H; ++i)
            a[i] = row[0][i] * half(1 / 16.f);
        clean(a, H * 2);
        const u32 wide = MEMORY + 2 * ROWS; // A token of a long text takes the place of the one MEMORY before it.
        for (u32 r = 0; r < PAIR * EACH * ROWS; ++r) {
            half *line = masked + r * wide;
            for (u32 t = learnt; t < position - tokens; ++t)
                line[t % MEMORY] = 0, flush(line + t % MEMORY, 2);
            for (u32 t = 0; t < ROWS; ++t)
                line[MEMORY + t] = t < tokens ? 0 : -1000;
            flush(line + MEMORY, ROWS * 2);
        }
        learnt = position - tokens;
        static const auto speed = [] {
            std::array<double, DIM / 2> a;
            for (u32 i = 0; i < DIM / 2; ++i)
                a[i] = std::pow(1e7, -double(i) / (DIM / 2));
            return a;
        }();
        const auto turns = [&](const char *name, u32 first, u32 rows) {
            half *c = at(name), *s = c + ROWS * rows * DIM;
            for (u32 t = 0; t < ROWS; ++t)
                for (u32 k = 0; k < rows; ++k) {
                    half *cosine = c + (t * rows + k) * DIM, *sine = s + (t * rows + k) * DIM;
                    for (u32 i = 0; i < DIM / 2 && !k; ++i) {
                        const double angle = (first + t) * speed[i];
                        cosine[i] = cosine[i + DIM / 2] = std::cos(angle), sine[i] = sine[i + DIM / 2] = std::sin(angle);
                    }
                    if (k)
                        std::memcpy(cosine, cosine - k * DIM, DIM * 2), std::memcpy(sine, sine - k * DIM, DIM * 2);
                }
            flush(c, 2 * ROWS * rows * DIM * 2);
        };
        turns("turns.old", learnt, DEEP * PAIR), turns("turns.new", position, 16 + PAIR), settle();
        const double from = now();
        drafter->compute(), guessing += now() - from;
        // Keep the keys and values of the tokens that count.
        constexpr u32 LINES = DEEP * PAIR;
        const half *learned = at("learned");
        clean(learned, 2 * LINES * ROWS * DIM * 2);
        for (u32 k = 0; k < 2; ++k)
            for (u32 j = 0; j < LINES; ++j) {
                half *to = at("memory") + ((2 * (j / PAIR) + k) * PAIR + j % PAIR) * MEMORY * DIM;
                for (u32 t = 0; t < tokens; ++t) {
                    half *line = to + (learnt + t) % MEMORY * DIM;
                    std::memcpy(line, learned + ((k * LINES + j) * ROWS + t) * DIM, DIM * 2), flush(line, DIM * 2);
                }
            }
        settle();
        note(position + 1);
        const half *select = at("select"), *guesses = at("guesses"), *thought = at("thought");
        most = std::min(most, ROWS - 1);
        clean(select, (ROWS - 1) * RANK * 2), clean(thought, most * H * 2);
        std::vector<int> found;
        std::vector<float> chances;
        int last = anchor;
        u32 chosen = 0;
        float chance = 1;
        constexpr u32 BLOCKS = EACH_PART / 64;
        std::vector<std::pair<float, u32>> best[ROWS]; // For each place, a score and where in the list, or behind it for a word that was said.
        pickers.run(most, [&](u32 t) {
            // The 16 best are among those that reach the sixteenth of the blocks' largest values.
            half tops[IN_PARTS * BLOCKS], sorted[IN_PARTS * BLOCKS];
            const half *line[IN_PARTS];
            for (u32 p = 0; p < IN_PARTS; ++p)
                line[p] = guesses + (p * (ROWS - 1) + t) * EACH_PART, flush(line[p], EACH_PART * 2);
            settle();
            for (u32 b = 0; b < IN_PARTS * BLOCKS; ++b) {
                const half *s = line[b / BLOCKS] + b % BLOCKS * 64;
                float16x8_t m = vld1q_f16(s);
                for (u32 i = 8; i < 64; i += 8)
                    m = vmaxq_f16(m, vld1q_f16(s + i));
                sorted[b] = tops[b] = vmaxvq_f16(m);
            }
            std::nth_element(sorted, sorted + BEST - 1, sorted + IN_PARTS * BLOCKS, std::greater<half>());
            auto &some = best[t];
            for (u32 b = 0; b < IN_PARTS * BLOCKS; ++b)
                for (u32 i = 0; tops[b] >= sorted[BEST - 1] && i < 64; ++i)
                    if (const half s = line[b / BLOCKS][b % BLOCKS * 64 + i]; s >= sorted[BEST - 1])
                        some.push_back({s, b * 64 + i});
            std::vector<float> also;
            score_said(thought + t * H, also);
            for (u32 k = 0; k < also.size(); ++k)
                if (also[k] >= float(sorted[BEST - 1]))
                    some.push_back({also[k], LISTED + k});
            std::partial_sort(some.begin(), some.begin() + BEST, some.end(), std::greater<>());
        });
        for (u32 t = 0; t < most; ++t) {
            const auto &some = best[t];
            const auto word_at = [&](u32 i) { return i < LISTED ? int(shorter[i]) : said[i - LISTED]; };
            float mixed[RANK], score[BEST], sum = 0;
            const int8_t *left = !t ? first_row : chosen < LISTED ? &before_short[size_t(chosen) * RANK] : before + size_t(last) * RANK;
            for (u32 i = 0; i < RANK; ++i)
                mixed[i] = float(left[i]) * float(before_scale[last]) * float(select[t * RANK + i]);
            for (u32 k = 0; k < BEST; ++k) {
                const u32 place = some[k].second;
                const int8_t *q = place < LISTED ? &after[size_t(place) * RANK] : after_all + size_t(word_at(place)) * RANK;
                float dot = 0;
                for (u32 i = 0; i < RANK; ++i)
                    dot += mixed[i] * q[i];
                score[k] = some[k].first + dot * float(place < LISTED ? after_scale[place] : after_all_scale[word_at(place)]);
            }
            const u32 k = std::max_element(score, score + BEST) - score;
            for (float v : score)
                sum += std::exp(v - score[k]);
            chance /= sum;
            if (chance < 0.02f)
                break;
            const int first = t > 1 ? found[t - 2] : t ? anchor : position ? text[position - 1] : EOS; // Two words before this one.
            ahead.add({word_at(some[k].second), last, first});
            chosen = some[k].second, found.push_back(last = word_at(chosen)), chances.push_back(chance);
        }
        found.resize(worthwhile(chances) - 1);
        if (const auto more = most && text.size() == position + 1 && setting("COPIES", 1) ? ::Form::copied(text, most) : std::vector<int>{}; !more.empty()) {
            for (size_t i = 0; i < more.size(); ++i)
                ahead.add({more[i], i ? more[i - 1] : anchor, i > 1 ? more[i - 2] : i ? anchor : position ? text[position - 1] : EOS});
            found = more;
        }
        drafting += now() - start;
        return found;
    }
    // How many tokens the next pass should take, if the guesses are right with these chances, for the most words a second.
    u32 worthwhile(const std::vector<float> &chance) const {
        // How often a guess was right on recorded replies when the drafter gave it and all before it this chance.
        const auto right = [](float c) { return c < 0.05f ? 0.01f : c < 0.1f ? 0.03f : c < 0.2f ? 0.08f : c < 0.35f ? 0.2f : c < 0.5f ? 0.38f : c < 0.7f ? 0.52f : c < 0.9f ? 0.81f : 0.97f; };
        // Milliseconds of a pass: the drafter, the last network and all else that is not a step, what flash costs for each token,
        // and the steps by their rows and by their experts, of which so many tokens want about so many.
        static constexpr float WANT[] = {0, 6, 9.4f, 12.4f, 15, 17.4f, 19.5f, 21.6f, 23.5f};
        const float more = TOP / 6.f;
        float expect = 1, best = 0;
        u32 use = 1;
        for (u32 n = 1; n <= chance.size() + 1; ++n) {
            u32 rows = MOST;
            for (const auto &net : nets[DELTA])
                if (net->tokens >= n && may_use(*net))
                    rows = std::min(rows, net->tokens);
            if (n > 1)
                expect += right(chance[n - 2]);
            if (const float rate = expect / (fixed + each * n + 39 * (0.77f + 0.03f * rows + 0.02f * more * WANT[n])); rate > best)
                best = rate, use = n;
        }
        return use;
    }
    // Copies of what cannot go back to an earlier place in the text: DeltaNet's states and the last tokens' lines. The caches of
    // the attention layers, and the drafter's memory, are ordered by place.
    struct Copy {
        std::vector<char> states;
        std::vector<std::pair<u32, std::array<float, Sights::SHORT>>> open;
        std::vector<int> text;
        u32 position = 0;
    };
    std::map<u32, Copy> copies;
    static constexpr size_t STATE_BYTES = MIB + 3 * 8192 * 2, PAST_BYTES = 9 * 4 * H * 2;
    void states_to(std::vector<char> &to) {
        to.resize((LAYERS - LAYERS / 4) * STATE_BYTES + PAST_BYTES);
        pool.run(LAYERS + 1, [&](u32 l) {
            if (l < LAYERS && full(l))
                return;
            const char *from = l < LAYERS ? at<char>("own" + std::to_string(l)) : at<char>("past");
            const size_t bytes = l < LAYERS ? STATE_BYTES : PAST_BYTES;
            clean(from, bytes), std::memcpy(&to[(l - l / 4) * STATE_BYTES], from, bytes);
        });
    }
    void states_from(const std::vector<char> &from) {
        pool.run(LAYERS + 1, [&](u32 l) {
            if (l < LAYERS && full(l))
                return;
            char *to = l < LAYERS ? at<char>("own" + std::to_string(l)) : at<char>("past");
            const size_t bytes = l < LAYERS ? STATE_BYTES : PAST_BYTES;
            std::memcpy(to, &from[(l - l / 4) * STATE_BYTES], bytes), clean(to, bytes);
        });
    }
    // Everything about the text to a file, and back, for the time that the program is not there. Only for long texts. `go` moves
    // bytes in one direction or the other. The attention layers' caches are written in whole blocks, and `some` names the copies.
    static constexpr u32 KIND = 0x504B0001;
    template <class Go> bool everything(Go go, const std::vector<u32> &some) {
        u32 head[4] = {KIND, BLOCK, LONG, position};
        if (!is_long() || !go(head, sizeof head) || head[0] != KIND || head[1] != BLOCK || head[2] != LONG || !head[3] || head[3] > PAST)
            return false;
        position = head[3], text.resize(position);
        std::vector<char> states;
        states_to(states); // For its size when reading.
        if (!go(text.data(), position * sizeof(int)) || !go(states.data(), states.size()))
            return false;
        states_from(states);
        for (u32 k = 0; k < LAYERS / 4; ++k) {
            char *cache = at<char>("cache" + std::to_string(4 * k + 3));
            const size_t bytes = (position + BLOCK - 1) / BLOCK * BLOCK_BYTES;
            Sights &s = sights[k];
            clean(cache, bytes);
            if (!go(cache, bytes) || !go(&s.count, sizeof s.count) || !go(s.open.data(), sizeof s.open) || !go(s.keys.data(), size_t(position / Sights::GROUP) * Sights::SHORT * 2) || s.count != position)
                return false;
            clean(cache, bytes);
        }
        half *memory = at("memory");
        constexpr size_t MEMORY_BYTES = size_t(2 * DEEP * PAIR) * LONG * DIM * 2;
        if (clean(memory, MEMORY_BYTES); !go(memory, MEMORY_BYTES))
            return false;
        clean(memory, MEMORY_BYTES);
        for (u32 which : some) {
            Copy &c = copies[which];
            c.states.resize(states.size()), c.open.resize(LAYERS / 4);
            if (!go(&c.position, sizeof c.position) || c.position > position || !go(c.states.data(), c.states.size()) || !go(c.open.data(), c.open.size() * sizeof c.open[0]))
                return false;
            c.text.assign(text.begin(), text.begin() + c.position);
        }
        return true;
    }
    bool store(FILE *f, const std::vector<u32> &some) {
        aside.wait(), readers.wait(), looked = 0;
        const std::vector<int> whole = text;
        const bool good = everything([&](void *p, size_t n) { return std::fwrite(p, 1, n, f) == n; }, some);
        return text = whole, good;
    }
    bool load(FILE *f, const std::vector<u32> &some) {
        reset(), text.clear();
        if (!everything([&](void *p, size_t n) { return std::fread(p, 1, n, f) == n; }, some))
            return reset(), text.clear(), copies.clear(), false;
        half *masked = at("masked");
        const u32 wide = MEMORY + 2 * ROWS;
        for (u32 r = 0; r < PAIR * EACH * ROWS; ++r)
            for (u32 t = position - std::min(position, MEMORY); t < position; ++t)
                masked[r * wide + t % MEMORY] = 0;
        clean(masked, PAIR * EACH * ROWS * wide * 2);
        return learnt = position, true;
    }
    void save(u32 which) {
        Copy &c = copies[which];
        aside.wait();
        states_to(c.states);
        c.open.clear();
        for (u32 k = 0; k < LAYERS / 4 && is_long(); ++k)
            c.open.push_back({sights[k].count, sights[k].open});
        c.text.assign(text.begin(), text.begin() + position), c.position = position;
    }
    void back(u32 which) {
        const Copy &c = copies.at(which);
        aside.wait(), readers.wait(), looked = 0;
        states_from(c.states);
        for (std::atomic<bool> &u : updated)
            u = true;
        for (u32 k = 0; k < LAYERS / 4 && is_long(); ++k)
            sights[k].count = c.open[k].first, sights[k].open = c.open[k].second, seen[k].reset(PAST, {SMALLER, PLACES});
        if (!is_long() && c.position < SPAN)
            std::fill(at("empty") + c.position, at("empty") + SPAN, half(-1000)), clean(at("empty") + c.position, (SPAN - c.position) * 2);
        // The drafter forgets what came later, and what that took the place of.
        half *masked = at("masked");
        const u32 wide = MEMORY + 2 * ROWS, end = std::min(position, c.position + MEMORY);
        for (u32 r = 0; r < PAIR * EACH * ROWS; ++r)
            for (u32 t = c.position; t < end; ++t)
                masked[r * wide + t % MEMORY] = -1000;
        clean(masked, PAIR * EACH * ROWS * wide * 2);
        text = c.text, position = c.position, learnt = position, noted = std::min<size_t>(noted, position);
    }
    void clear() { early = useful = in_time = dropped = forecasting = 0, choosing = running = reading = waiting = looking = picking = drafting = 0, sighting = moved = 0, missed = tried = renewed = layers_late = 0, std::fill(kinds, kinds + KINDS, 0), guessing = embedding = slots_used = slots_there = 0; }
    void times(const char *what, u32 passes, u32 tokens, double took) const {
        const auto ms = [&](double us) { return us / passes / 1e3; };
        std::printf("%s: %u tokens in %u passes, %.2f tokens/s, %.2f tokens a pass from %.2f tried\n", what, tokens, passes, tokens / took * 1e6,
                    double(tokens) / passes, double(tried) / passes);
        std::printf("  a pass %.1f ms: networks %.1f, choosing %.1f and reading %.2f for %.1f missing experts, drafting %.1f, "
                    "waiting for the CPU %.2f, looking up %.2f, picking the words %.2f. The NPU waited for flash in %.1f layers. Networks: first %.2f, DeltaNet %.3f, attention %.3f, last %.2f, drafter %.2f. Its word %.2f. %.1f experts a layer in %.1f slots\n",
                    ms(took), ms(running), ms(choosing), ms(reading), double(missed) / passes, ms(drafting), ms(waiting), ms(looking), ms(picking),
                    double(layers_late) / passes, ms(kinds[FIRST]), ms(kinds[WORDS_TOO] + kinds[DELTA]) / 29, ms(kinds[ATTENTION]) / 10, ms(kinds[LAST]), ms(guessing), ms(embedding),
                    slots_used / passes / LAYERS, slots_there / passes / LAYERS);
        if (early)
            std::printf("  read early: %.1f a pass, %.1f of them useful, %.1f in time, %.1f dropped. Forecasts took %.2f ms\n", early / passes, useful / passes, in_time / passes, dropped / passes, ms(forecasting));
        if (is_long()) {
            u32 dropped = 0;
            for (const Places &p : seen)
                dropped += p.dropped;
            std::printf("  what to look at: %.2f ms a pass, networks %.3f a layer, %.1f groups moved a layer, %u found no place so far\n", ms(sighting), ms(kinds[LOOKS]) / 10, moved / passes / 10, dropped);
        }
    }
};

#include "prompt.h"
#include "keeper.h"
#include "serve.h"

// With `follow`, the reply is that text whatever the networks say, so that versions can be compared on the same words.
// What the speed is without the passes that something else on the phone held up: every pass counts as long as the median of
// those with as many tokens. On battery with the display off Android drops the clocks now and then.
static void calm_speed(const std::vector<std::pair<u32, double>> &took, size_t words) {
    std::map<u32, std::vector<double>> by;
    for (const auto &[tokens, ms] : took)
        by[tokens].push_back(ms);
    double sum = 0;
    u32 late = 0;
    for (auto &[tokens, some] : by) {
        std::sort(some.begin(), some.end());
        const double middle = some[some.size() / 2];
        sum += middle * some.size(), late += std::count_if(some.begin(), some.end(), [&](double ms) { return ms > 1.4 * middle; });
    }
    std::printf("undisturbed: %.2f tokens/s, %u of %zu passes were held up\n", words / sum * 1e3, late, took.size());
    if (std::getenv("PASSES"))
        for (const auto &[tokens, ms] : took)
            std::printf("PASS %u %.2f\n", tokens, ms);
}

static void answer(Model &m, Prompt &reader, const std::vector<int> &prompt, const std::vector<int> &follow, u32 most, u32 width) {
    double start = now();
    u32 passes = 0;
    int next = 0;
    std::vector<int> guess;
    m.reset(), m.text = prompt, m.reply_from = prompt.size();
    m.clear();
    m.taste = {};
    for (const char *one : {"t=", "p=", "k=", "m=", "a="}) // For tests: TASTE_t=1 and so on.
        if (const char *v = std::getenv((std::string("TASTE_") + one[0]).c_str()); v && follow.empty())
            m.taste.take(one + std::string(v));
    static u32 texts = 0;
    if (std::getenv("TRACE"))
        m.trace = std::fopen(("trace" + (texts ? "." + std::to_string(texts) : "") + ".bin").c_str(), "wb");
    ++texts;
    if (setting("LOTS", 1)) { // Everything at once.
        next = reader.run();
        if (!follow.empty())
            next = follow[0];
        m.text.push_back(next);
        if (width > 1)
            guess = m.draft(1, width - 1);
        std::printf("first word after %.1f ms\n", (now() - start) / 1e3);
    }
    while (m.position < prompt.size()) {
        u32 tokens = std::min<u32>(width, prompt.size() - m.position);
        const auto best = m.pass(tokens, m.position + tokens == prompt.size());
        next = m.position + tokens == prompt.size() ? m.word(tokens - 1, best[tokens - 1]) : 0, m.keep(tokens), ++passes, m.tried += tokens;
        if (m.position == prompt.size())
            m.text.push_back(next);
        if (width > 1)
            guess = m.draft(tokens, m.position < prompt.size() ? 0 : width - 1);
    }
    m.times("prompt", std::max(passes, 1u), prompt.size(), now() - start);
    if (m.trace)
        std::fclose(m.trace), m.trace = nullptr;
    m.clear();
    start = now(), passes = 0;
    // `text` ends with a word that is written but not yet read.
    std::vector<int> reply{next};
    if (!follow.empty())
        most = std::min<u32>(most, follow.size());
    u32 agreed = 0;
    std::vector<std::pair<u32, double>> took; // The tokens and ms of each pass.
    double before = start;
    const auto over = [&] { return reply.back() == END || reply.back() == EOS || reply.size() >= most; };
    while (!over()) {
        m.text.insert(m.text.end(), guess.begin(), guess.end());
        u32 tokens = 1 + guess.size();
        auto best = m.pass(tokens);
        ++passes, m.tried += tokens, guess.resize(tokens - 1);
        took.push_back({tokens, (now() - before) / 1e3}), before = now();
        for (u32 k = 0; k < tokens && !follow.empty(); ++k)
            if (const size_t at = reply.size() + k; at < follow.size()) {
                agreed += (!k || guess[k - 1] == follow[at - 1]) && best[k] == follow[at];
                best[k] = follow[at];
            }
        const u32 right = m.passed(best, guess, [](u32, int id) { return id; });
        m.text.resize(m.position + 1 + right), m.text.push_back(best[right]);
        for (u32 k = 0; k <= right && !over(); ++k)
            reply.push_back(best[k]);
        if (over())
            break;
        m.keep(1 + right);
        guess = width > 1 ? m.draft(1 + right, width - 1) : std::vector<int>{};
    }
    m.times("reply", passes, reply.size() - 1, now() - start);
    calm_speed(took, reply.size() - 1);
    if (!follow.empty())
        std::printf("agreed with %u of its %zu words\n", agreed, reply.size() - 1);
    std::printf("IDS");
    for (int id : reply)
        if (id != END && id != EOS)
            std::printf(" %d", id);
    std::printf("\n");
}

// The model as serve.h wants it.
struct Phone {
    Model &m;
    Prompt &reader;
    Warm &warm;
    std::vector<int> guess;
    const u32 width = std::clamp<u32>(setting("WIDTH", m.widest()), 1, m.widest());
    // The networks for prompts start at a multiple of LOT. Up to this many tokens, those for replies are as fast.
    static constexpr u32 FEW = 48;

    u32 at() const { return m.position; }
    const std::vector<int> &text() const { return m.text; }
    void forget() { m.reset(), m.text.clear(), guess.clear(); }
    void save(u32 copy) { m.save(copy); }
    bool store(FILE *f, const std::vector<u32> &some) { return m.store(f, some); }
    bool load(FILE *f, const std::vector<u32> &some) { return guess.clear(), m.load(f, some); }
    void back(u32 copy) { m.back(copy), guess.clear(); }
    int read(const std::vector<int> &ids, const std::function<void(u32)> &told) {
        m.give_way(), m.spread_out();
        m.text = ids, m.reply_from = ids.size(), m.noted = std::min<size_t>(m.noted, m.position), m.clear(), guess.clear();
        const u32 end = ids.size();
        int next = 0;
        while (m.position < end) {
            const u32 left = end - m.position, over = m.position % LOT;
            if (!over && left > FEW) {
                reader.told = told, next = reader.run();
                m.text.push_back(next);
                if (width > 1)
                    guess = m.draft(1, width - 1);
                break;
            }
            u32 tokens = std::min(width, left);
            if (left > FEW + LOT - over)
                tokens = std::min(tokens, LOT - over);
            const auto best = m.pass(tokens, tokens == left); // It may take fewer.
            const bool last = tokens == left;
            next = last ? m.word(tokens - 1, best[tokens - 1]) : 0, m.keep(tokens);
            if (last)
                m.text.push_back(next);
            if (width > 1)
                guess = m.draft(tokens, last ? width - 1 : 0);
            if (m.position % 32 < tokens)
                told(m.position);
        }
        told(end);
        return next;
    }
    u32 passes = 0, said = 0;
    double spent = 0;
    std::vector<int> go() {
        const double start = now();
        m.give_way();
        m.text.insert(m.text.end(), guess.begin(), guess.end());
        u32 tokens = 1 + guess.size();
        auto best = m.pass(tokens); // It may take fewer.
        guess.resize(tokens - 1);
        const u32 right = m.passed(best, guess, [&](u32 t, int id) { return Form::next(m.text, m.position + 1 + t, id); });
        m.text.resize(m.position + 1 + right), m.text.push_back(best[right]);
        std::vector<int> words(best.begin(), best.begin() + right + 1);
        m.keep(1 + right);
        guess = width > 1 ? m.draft(1 + right, width - 1) : std::vector<int>{};
        return ++passes, said += words.size(), spent += now() - start, words;
    }
    void like(const Taste &taste) { m.taste = taste; }
    void leave_room(u32 mib) { m.for_others = mib; }
    // Nobody asks anything now. Returns whether memory is short all the same.
    bool rest() { return m.give_way(~0u), m.grown.empty() && available() < std::min<size_t>(LOW, m.for_others / 2); }
    const size_t LOW = size_t(setting("LOW", 700));
    void busy(bool on) {
        if (!on && passes)
            m.times(("reply up to token " + std::to_string(m.position)).c_str(), passes, said, spent);
        passes = said = 0, spent = 0;
        if (on)
            idle = false, idle.notify_all(), warm.keep();
        else
            m.aside.wait(), warm.rest(), idle = true;
    }
};

#ifndef NO_MAIN
int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const double begun = [] { // With the time that Android took to begin.
        char all[1024] = {};
        if (FILE *f = std::fopen("/proc/self/stat", "r"))
            std::ignore = std::fread(all, 1, sizeof all - 1, f), std::fclose(f);
        unsigned long long ticks = 0;
        const char *rest = std::strrchr(all, ')');
        timespec boot{}, here{};
        clock_gettime(CLOCK_BOOTTIME, &boot), clock_gettime(CLOCK_MONOTONIC, &here);
        if (!rest || std::sscanf(rest + 1, " %*c %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %llu", &ticks) != 1)
            return now();
        return now() - ((boot.tv_sec + boot.tv_nsec / 1e9) - double(ticks) / sysconf(_SC_CLK_TCK)) * 1e6;
    }();
    const bool serves = argc == 6 && !std::strcmp(argv[4], "serve"); // Then IDS is a port. SECRET is what the app has to say.
    // An app that starts this program holds the other end of a pipe, and so does the keeper for the engine. When it ends, however
    // that comes about, this ends too. LIFE is the number of the pipe.
    if (const char *life = std::getenv("LIFE"))
        std::thread([f = std::atoi(life)] {
            char c;
            for (ssize_t n; (n = ::read(f, &c, 1)) > 0 || (n < 0 && errno == EINTR);)
                ;
            _exit(0);
        }).detach();
    if (argc != 6)
        return std::printf("usage: chat GRAMS PLACES FLOOR NEW IDS\n       chat GRAMS PLACES FLOOR serve PORT\n"), 2;
    if (serves && std::getenv("KEEP")) { // Only keeps the port, and starts this program again on the next one when it is needed.
        unsetenv("KEEP");
        const int port = std::atoi(argv[5]);
        constexpr int LIFE = 100;
        setenv("LIFE", "100", 1);
        const std::string inside = std::to_string(port + 1), context = std::to_string(u32(setting("CONTEXT", MOST_BLOCKS * BLOCK)));
        static int life[2]; // The engine gets the end to read from.
        if (pipe2(life, O_CLOEXEC))
            return std::printf("FAIL no pipe\n"), 1;
        return Keeper{"{\"model\": \"Qwen4 35B A3B\", \"context\": " + context + "}", std::getenv("SECRET") ? std::getenv("SECRET") : "", port, port + 1, [&] {
                          const pid_t p = fork();
                          if (!p) // Between the two only what is safe while other threads hold locks. The name of the pipe is always the same.
                              dup2(life[0], LIFE), execl("/proc/self/exe", argv[0], argv[1], argv[2], argv[3], "serve", inside.c_str(), nullptr), _exit(127);
                          return p;
                      }}.run() ? 0 : 1;
    }
    std::vector<std::vector<int>> prompts, follows;
    std::vector<std::string> settings;
    const auto lines = serves ? std::vector<char>{} : whole<char>(argv[5]);
    for (auto at = lines.begin(); at != lines.end();) {
        const auto end = std::find(at, lines.end(), '\n');
        std::string line(at, end), before;
        for (size_t cut; line.find('=') != line.npos && (cut = line.find(' ')) != line.npos; line.erase(0, cut + 1))
            before += line.substr(0, cut) + " ";
        settings.push_back(before), prompts.emplace_back(), follows.emplace_back();
        for (std::vector<int> *to : {&prompts.back(), &follows.back()}) { // A reply to follow comes behind a bar.
            const size_t bar = line.find('|');
            for (char *p = line.data(), *next; std::strtol(p, &next, 10), next != p; p = next)
                to->push_back(std::strtol(p, nullptr, 10));
            line.erase(0, bar == line.npos ? bar : bar + 1);
        }
        at = end == lines.end() ? end : end + 1;
    }
    const u32 most = std::atoi(argv[4]);
    for (const auto &p : prompts) {
        const size_t all = p.size() + most + MOST;
        if (p.empty() || all > MOST_BLOCKS * BLOCK)
            return std::printf("FAIL a prompt holds %zu tokens\n", p.size()), 1;
        if (all > (is_long() ? PAST : USUALLY - MOST) || setting("FAR", 0))
            allow_long(all);
    }
    const u32 context = serves ? u32(setting("CONTEXT", MOST_BLOCKS * BLOCK)) : 0;
    if (context > USUALLY)
        allow_long(context);
    static Model m(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    if (std::getenv("PROBE"))
        return m.settle_down(), m.reset(), m.probe(), std::fflush(stdout), _exit(0), 0;
    static Prompt reader(m);
    reader.open(), m.settle_down(), tidy();
    if (const u32 many = setting("SHED", 0)) { // To see whether the phone gets it back.
        size_t bytes = 0;
        const double start = now();
        std::printf("%zu MiB available\n", available());
        for (u32 i = 0; i < many; ++i)
            bytes += m.shrink();
        std::printf("gave %zu MiB back in %.1f ms\n", bytes >> 20, (now() - start) / 1e3);
        for (u32 i = 0; i < 12; ++i)
            std::printf("  %.1f s: %zu MiB available, %zu free\n", (now() - start) / 1e6, available(), memory("MemFree:")), usleep(i < 6 ? 300000 : 2000000);
    }
    std::thread([] { stay_on(7), m.watch(); }).detach();
    std::printf("ready to read prompts after %.1f s, %zu MiB available\n", (now() - begun) / 1e6, available());
    stay_awake();
    static Warm warm;
    if (!setting("SWAP", 0))
        warm.start();
    if (serves) {
        m.reset(), m.watcher = setting("WATCH", 1), calm = setting("CALM", 1);
        static Phone phone{m, reader, warm, {}};
        static Serve<Phone> server{phone, "Qwen4 35B A3B", std::getenv("SECRET") ? std::getenv("SECRET") : "", context};
        server.idle = setting("IDLE", 0), server.soon = setting("SOON", 20), server.shelf = own_file("chat.state");
        // For two seconds, because Android gives memory back a moment after an app has closed.
        server.short_of_memory = [poor = 0]() mutable { return (poor = phone.rest() ? poor + 1 : 0) >= 8; };
        m.wished = std::atoi(argv[2]), m.for_others = size_t(setting("ROOM", std::atoi(argv[3]) + setting("SPARE", 250)));
        const double before = now();
        if (server.load())
            std::printf("a chat of %u tokens is back after %.2f s\n", m.position, (now() - before) / 1e6);
        phone.busy(false);
        const bool good = server.run(std::atoi(argv[5]));
        std::printf("leaves at %u tokens\n", m.position), std::fflush(stdout), _exit(good ? 0 : 1);
    }
    for (size_t i = 0; i < prompts.size(); ++i) {
        std::string &some = settings[i];
        for (size_t cut; (cut = some.find(' ')) != some.npos; some.erase(0, cut + 1))
            setenv(some.substr(0, some.find('=')).c_str(), some.substr(some.find('=') + 1, cut - some.find('=') - 1).c_str(), 1);
        m.watcher = setting("WATCH", 1), calm = setting("CALM", 1);
        warm.keep();
        answer(m, reader, prompts[i], follows[i], most, std::clamp<u32>(setting("WIDTH", m.widest()), 1, m.widest()));
        warm.rest();
        const auto [here, gone] = Warm::own();
        std::printf("own memory %zu MiB and %zu in swap, %zu came back so far, %.1f ms a round\n", here, gone, warm.back >> 8, warm.took / std::max<size_t>(warm.rounds, 1) / 1e3);
    }
    std::printf("available at the end: %zu MiB\n", available());
    std::fflush(stdout);
    _exit(0);
}
#endif
