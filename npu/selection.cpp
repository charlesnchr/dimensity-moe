// Select 12 of 48 INT4 experts by run-time index, run them on the matrix unit, and compare ways to
// do it. usage: selection METHOD...
// Reads experts12.net, mix.elf, lanes.elf, select.elf, steer.elf, graft.bin and argmax.bin from the
// current directory.
//   mix      no experts: our scalar code does arithmetic on random inputs, checked by the CPU
//   lanes    the same with our vector code, 64 lanes at a time
//   gather   Neuron's GATHER copies the experts on the vector unit
//   batch    a recorded OpenCL command list copies them, started by the vector unit
//   kernel   our own code on the vector unit copies them with the unit's copy engine
//   graft    the same code, started by Neuron in place of its own ARGMAX kernel
//   steer    our own code on the vector unit writes their addresses into the matrix unit's command list
//   address  the CPU writes the same addresses
// steer and address copy nothing. The matrix unit reads the experts where they lie.
// Each method gets a timed loop without checks and a loop that checks every byte. Outputs are
// written for selection.py, which compares them with exact arithmetic.
#include <algorithm>
#include <android/hardware_buffer.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <neuron/api/NeuronAdapter.h>
#include <set>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using u32 = uint32_t;
using id = void *;
constexpr size_t TILE = 512 << 10, EXPERT = 3 * TILE, BANK = 48, COUNT = 12, REAL = 8192;
#define TRY(call)                                                                                  \
    if (int rc = (call))                                                                           \
    return std::printf("FAIL %s rc=%d\n", #call, rc), false

static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static uint64_t mix(uint64_t i) {
    uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}
static std::vector<unsigned char> load(const char *path) {
    std::vector<unsigned char> d;
    if (FILE *f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END);
        d.resize(std::ftell(f));
        std::rewind(f);
        if (std::fread(d.data(), 1, d.size(), f) != d.size())
            d.clear();
        std::fclose(f);
    }
    return d;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}
// Our open dma-bufs whose name contains `text`.
static std::set<int> buffers(const char *text) {
    std::set<int> found;
    DIR *d = opendir("/proc/self/fd");
    while (dirent *e = readdir(d)) {
        char t[256];
        ssize_t n = readlinkat(dirfd(d), e->d_name, t, 255);
        if (n > 0 && (t[n] = 0, std::strstr(t, text)))
            found.insert(std::atoi(e->d_name));
    }
    closedir(d);
    return found;
}
static void sync(int fd, uint64_t flags) {
    dma_buf_sync s{flags | DMA_BUF_SYNC_RW};
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

// The hints a shell process may set. Raising the CPU or DDR level makes compute() return 5.
static bool hurry(NeuronExecution *run) {
    TRY(NeuronExecution_setCacheFlushHint(run, 3));
    TRY(NeuronExecution_setBoostHint(run, 100));
    TRY(NeuronExecution_setQosByKind(run, NEURON_QOS_KIND_SYSTEM_SCENARIO_HINT,
                                     NEURON_SYSTEM_SCENARIO_HINT_PERFORMANCE));
    return true;
}

struct Buffer {
    AHardwareBuffer *raw = nullptr;
    NeuronMemory *memory = nullptr;
    int fd = -1;
    size_t size;
    explicit Buffer(size_t bytes) : size(bytes) {
        auto before = buffers("dmabuf");
        AHardwareBuffer_Desc d{};
        d.width = bytes;
        d.height = d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                  AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        if (AHardwareBuffer_allocate(&d, &raw))
            return;
        for (int f : buffers("dmabuf"))
            if (!before.count(f) && lseek(f, 0, SEEK_END) >= off_t(bytes))
                fd = f;
        NeuronMemory_createFromAHardwareBuffer(raw, &memory);
    }
    char *lock() {
        void *p = nullptr;
        AHardwareBuffer_lock(
            raw, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1,
            nullptr, &p);
        return static_cast<char *>(p);
    }
    void unlock() { AHardwareBuffer_unlock(raw, nullptr); }
};

// Twelve experts on the matrix unit, with their weights bound once.
struct Matrix {
    NeuronModel *model = nullptr;
    NeuronCompilation *compiled = nullptr;
    NeuronExecution *run = nullptr;
    std::vector<size_t> outs;
    size_t input = 0, output = 0;
    bool open(const std::vector<unsigned char> &net) {
        TRY(NeuronModel_restoreFromCompiledNetwork(&model, &compiled, net.data(), net.size()));
        TRY(NeuronExecution_create(compiled, &run));
        if (!hurry(run))
            return false;
        TRY(NeuronCompilation_getInputPaddedSize(compiled, 0, &input));
        for (size_t n; !NeuronCompilation_getOutputPaddedSize(compiled, outs.size(), &n);)
            outs.push_back(n), output += n;
        return true;
    }
    // Expert e starts at `stride * e` in `weights`.
    bool bind(Buffer &x, Buffer &weights, Buffer &y, size_t stride) {
        for (size_t e = 0, at = 0; e < COUNT; at += outs[e++]) {
            TRY(NeuronExecution_setInputFromMemory(run, 4 * e, nullptr, x.memory, e * input,
                                                   input));
            for (size_t j = 0; j < 3; ++j)
                TRY(NeuronExecution_setInputFromMemory(run, 4 * e + 1 + j, nullptr, weights.memory,
                                                       e * stride + j * TILE, 2 * TILE));
            TRY(NeuronExecution_setOutputFromMemory(run, e, nullptr, y.memory, at, outs[e]));
        }
        return true;
    }
    bool go() {
        TRY(NeuronExecution_compute(run));
        return true;
    }
};

// The matrix unit's command list, which the driver keeps mapped in our process. A LOAD command is
// 0xA5 << 24 | position << 12 | 2 << 7 | 43, and its word 25 is the weight address over 32.
struct Commands {
    u32 *list = nullptr;
    int fd = -1;
    size_t size = 0;
    u32 base = 0;
    std::vector<int> where = std::vector<int>(3 * COUNT);
    bool find(size_t stride) {
        for (int f : buffers("APUCB0")) {
            const size_t bytes = lseek(f, 0, SEEK_END);
            void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
            if (p == MAP_FAILED)
                continue;
            auto *w = static_cast<u32 *>(p);
            std::vector<int> at;
            for (size_t i = 0; i + 44 < bytes / 4; ++i)
                if (w[i] >> 24 == 0xA5 && (w[i] & 0xFFF) == (2 << 7 | 43))
                    at.push_back(int(i) + 26), i += 43;
            u32 low = ~0u;
            for (int i : at)
                low = std::min(low, w[i]);
            std::vector<int> found(3 * COUNT, -1);
            for (int i : at)
                for (size_t k = 0; k < 3 * COUNT; ++k)
                    if (w[i] - low == u32((k / 3 * stride + k % 3 * TILE) >> 5))
                        found[k] = i;
            // Every load must match a different offset, or this is some other list.
            if (low && at.size() == 3 * COUNT &&
                std::set<int>(found.begin(), found.end()).size() == 3 * COUNT &&
                !std::count(found.begin(), found.end(), -1)) {
                list = w, fd = f, size = bytes, base = low, where = found;
                return true;
            }
            munmap(p, bytes);
        }
        std::printf("FAIL no command list matches the bound offsets\n");
        return false;
    }
    void write(const int *pick) {
        sync(fd, DMA_BUF_SYNC_START);
        for (size_t k = 0; k < 3 * COUNT; ++k)
            list[where[k]] = base + u32((pick[k / 3] * EXPERT + k % 3 * TILE) >> 5);
        sync(fd, DMA_BUF_SYNC_END);
    }
};

static NeuronDevice *vector_unit() {
    u32 n = 0;
    Neuron_getDeviceCount(&n);
    for (u32 i = 0; i < n; ++i) {
        NeuronDevice *d = nullptr;
        const char *name = "";
        Neuron_getDevice(i, &d), NeuronDevice_getName(d, &name);
        if (!std::strcmp(name, "mtk-dsp"))
            return d;
    }
    return nullptr;
}

// Neuron starts a vector kernel in a fraction of the time OpenCL takes. It keeps the kernel's code in
// buffers mapped in our process, so prepare an ARGMAX whose input and output are the size of the bank
// and of 12 experts, and put our function where its kernel lies. Neuron then calls ours, once.
struct Graft {
    NeuronExecution *run = nullptr;
    std::vector<std::pair<int, char *>> copies; // buffer and address of each copy of the code
    std::vector<size_t> where;                  // our 12 instructions that load an index
    bool open(Buffer &bank, Buffer &to, const std::vector<unsigned char> &theirs,
              const std::vector<unsigned char> &ours) {
        NeuronModel *m = nullptr;
        NeuronCompilation *c = nullptr;
        TRY(NeuronModel_create(&m));
        u32 in_dims[] = {2304, 2048, 16}, out_dims[] = {2304, 2048};
        static_assert(size_t(2304) * 2048 * 16 == BANK * EXPERT);
        static_assert(size_t(2304) * 2048 * 4 == COUNT * EXPERT);
        NeuronOperandType data{NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 3, in_dims, 0.05f, 0};
        NeuronOperandType axis{NEURON_INT32, 0, nullptr, 0, 0};
        NeuronOperandType result{NEURON_TENSOR_INT32, 2, out_dims, 0, 0};
        for (auto *t : {&data, &axis, &result})
            TRY(NeuronModel_addOperand(m, t));
        const int32_t last = 2;
        const u32 ins[] = {0, 1}, outs[] = {2};
        TRY(NeuronModel_setOperandValue(m, 1, &last, sizeof last));
        TRY(NeuronModel_addOperation(m, NEURON_ARGMAX, 2, ins, 1, outs));
        TRY(NeuronModel_identifyInputsAndOutputs(m, 1, ins, 1, outs));
        TRY(NeuronModel_finish(m));
        NeuronDevice *unit = vector_unit();
        TRY(NeuronCompilation_createForDevices(m, &unit, 1, &c));
        TRY(NeuronCompilation_finish(c));
        TRY(NeuronExecution_create(c, &run));
        if (!hurry(run))
            return false;
        TRY(NeuronExecution_setInputFromMemory(run, 0, nullptr, bank.memory, 0, BANK * EXPERT));
        TRY(NeuronExecution_setOutputFromMemory(run, 0, nullptr, to.memory, 0, COUNT * EXPERT));
        // The buffers holding code appear with the first run, which is still a real ARGMAX.
        if (!replace(theirs, ours)) {
            TRY(NeuronExecution_compute(run));
            if (!replace(theirs, ours))
                return std::printf("FAIL Neuron's kernel code was not found\n"), false;
        }
        return true;
    }
    bool replace(const std::vector<unsigned char> &theirs, const std::vector<unsigned char> &ours) {
        where.clear();
        for (size_t i = 0; i + 4 <= ours.size(); i += 2) {
            u32 word;
            std::memcpy(&word, &ours[i], 4);
            if (word >> 12 == 0x7ab1e && (word & 127) == 0x37)
                where.push_back(i);
        }
        if (where.size() != COUNT || theirs.size() < ours.size())
            return std::printf("FAIL our function does not fit\n"), false;
        for (int f : buffers("APUBUF0")) {
            const size_t bytes = lseek(f, 0, SEEK_END);
            void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
            if (p == MAP_FAILED)
                continue;
            if (void *at = memmem(p, bytes, theirs.data(), theirs.size())) {
                sync(f, DMA_BUF_SYNC_START);
                std::memcpy(at, ours.data(), ours.size());
                sync(f, DMA_BUF_SYNC_END);
                copies.push_back({f, static_cast<char *>(at)});
            } else {
                munmap(p, bytes);
            }
        }
        return !copies.empty();
    }
    void write(const int *pick) {
        for (auto &[fd, code] : copies) {
            sync(fd, DMA_BUF_SYNC_START);
            for (size_t k = 0; k < COUNT; ++k) {
                u32 word;
                std::memcpy(&word, code + where[k], 4);
                word = u32(pick[k]) << 12 | (word & 0xfff);
                std::memcpy(code + where[k], &word, 4);
            }
            sync(fd, DMA_BUF_SYNC_END);
        }
    }
};

struct Gather {
    NeuronExecution *run = nullptr;
    bool open(Buffer &bank, Buffer &at, Buffer &to) {
        NeuronModel *m = nullptr;
        NeuronCompilation *c = nullptr;
        TRY(NeuronModel_create(&m));
        u32 in_dims[] = {BANK, 1536, 1024}, at_dims[] = {COUNT}, out_dims[] = {COUNT, 1536, 1024};
        NeuronOperandType data{NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 3, in_dims, 0.05f, 0};
        NeuronOperandType axis{NEURON_INT32, 0, nullptr, 0, 0};
        NeuronOperandType index{NEURON_TENSOR_INT32, 1, at_dims, 0, 0};
        NeuronOperandType result{NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 3, out_dims, 0.05f, 0};
        for (auto *t : {&data, &axis, &index, &result})
            TRY(NeuronModel_addOperand(m, t));
        const int32_t zero = 0;
        const u32 ins[] = {0, 1, 2}, outs[] = {3}, model_ins[] = {0, 2};
        TRY(NeuronModel_setOperandValue(m, 1, &zero, sizeof zero));
        TRY(NeuronModel_addOperation(m, NEURON_GATHER, 3, ins, 1, outs));
        TRY(NeuronModel_identifyInputsAndOutputs(m, 2, model_ins, 1, outs));
        TRY(NeuronModel_finish(m));
        TRY(NeuronCompilation_create(m, &c));
        TRY(NeuronCompilation_finish(c));
        TRY(NeuronExecution_create(c, &run));
        if (!hurry(run))
            return false;
        TRY(NeuronExecution_setInputFromMemory(run, 0, nullptr, bank.memory, 0, BANK * EXPERT));
        TRY(NeuronExecution_setInputFromMemory(run, 1, nullptr, at.memory, 0, COUNT * 4));
        TRY(NeuronExecution_setOutputFromMemory(run, 0, nullptr, to.memory, 0, COUNT * EXPERT));
        return true;
    }
};

// The vector unit through MediaTek's OpenCL runtime. No header for its extensions is public. The
// constants were found by calling it and reading its own error messages.
struct Vector {
    static constexpr uint64_t IMPORT_FD = 1 << 16, BATCH_INPUT = 1 << 11;
    void *lib = nullptr;
    id context = nullptr, queue = nullptr, batch = nullptr, kernel = nullptr;
    std::vector<id> experts;
#define CL(name, result, ...) result (*name)(__VA_ARGS__) = nullptr
    CL(clGetPlatformIDs, int, u32, id *, u32 *);
    CL(clGetDeviceIDs, int, id, uint64_t, u32, id *, u32 *);
    CL(clCreateContext, id, const intptr_t *, u32, const id *, void *, void *, int *);
    CL(clCreateCommandQueue, id, id, id, uint64_t, int *);
    CL(clCreateBufferMTK, id, id, uint64_t, size_t, void *, int *, const char *);
    CL(clCreateSubBuffer, id, id, uint64_t, u32, const void *, int *);
    CL(clSetKernelArg, int, id, u32, size_t, const void *);
    CL(clFinish, int, id);
    CL(clCreateBatchMTK, id, id, id, const char *, const void *, int *);
    CL(clBatchCopyBufferMTK, int, id, id, id, size_t, size_t, size_t, u32, const id *, id *,
       const char *);
    CL(clFinalizeBatchMTK, int, id);
    CL(clSetBatchArgMTK, int, id, u32, size_t, const void *);
    CL(clEnqueueBatchMTK, int, id, id, u32, const id *, id *);
    CL(ciCreateKernelWithBinaryMTK, id, id, id, const char *, const unsigned char *, size_t, int *);
    CL(ciEnqueueNDRangeKernelMTK, int, id, id, u32, const size_t *, u32, const id *, id *);
#undef CL
    id device = nullptr;
    bool open() {
        lib = dlopen("/system_ext/lib64/libmvpu_runtime_30.mtk.so", RTLD_NOW);
        if (!lib)
            return std::printf("FAIL %s\n", dlerror()), false;
#define GET(name) *reinterpret_cast<void **>(&name) = dlsym(lib, #name)
        GET(clGetPlatformIDs), GET(clGetDeviceIDs), GET(clCreateContext);
        GET(clCreateCommandQueue), GET(clCreateBufferMTK), GET(clCreateSubBuffer);
        GET(clSetKernelArg), GET(clFinish), GET(clCreateBatchMTK), GET(clBatchCopyBufferMTK);
        GET(clFinalizeBatchMTK), GET(clSetBatchArgMTK), GET(clEnqueueBatchMTK);
        GET(ciCreateKernelWithBinaryMTK), GET(ciEnqueueNDRangeKernelMTK);
#undef GET
        id platform = nullptr;
        int e = 0;
        TRY(clGetPlatformIDs(1, &platform, nullptr));
        TRY(clGetDeviceIDs(platform, 0xFFFFFFFF, 1, &device, nullptr));
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &e);
        TRY(e);
        queue = clCreateCommandQueue(context, device, 0, &e);
        TRY(e);
        return true;
    }
    id import(int fd, size_t bytes, const char *name) {
        int e = 0;
        id b = clCreateBufferMTK(context, 1 | IMPORT_FD, bytes, &fd, &e, name);
        if (e)
            std::printf("FAIL import %s rc=%d\n", name, e);
        return b;
    }
    bool record(id bank, id to) {
        int e = 0;
        for (size_t k = 0; k < BANK; ++k) {
            const size_t region[] = {k * EXPERT, EXPERT};
            experts.push_back(clCreateSubBuffer(bank, 1, 0x1220, region, &e));
            TRY(e);
        }
        batch = clCreateBatchMTK(context, device, "select", nullptr, &e);
        TRY(e);
        for (size_t k = 0; k < COUNT; ++k) {
            const std::string n = std::to_string(k);
            id slot = clCreateBufferMTK(context, 1 | BATCH_INPUT, EXPERT, nullptr, &e,
                                        ("slot" + n).c_str());
            TRY(e);
            TRY(clBatchCopyBufferMTK(batch, slot, to, 0, k * EXPERT, EXPERT, 0, nullptr, nullptr,
                                     ("copy" + n).c_str()));
        }
        TRY(clFinalizeBatchMTK(batch));
        return true;
    }
    bool replay(const int *pick) {
        for (u32 k = 0; k < COUNT; ++k)
            TRY(clSetBatchArgMTK(batch, k, sizeof(id), &experts[pick[k]]));
        TRY(clEnqueueBatchMTK(queue, batch, 0, nullptr, nullptr));
        TRY(clFinish(queue));
        return true;
    }
    bool program(const std::vector<unsigned char> &elf, std::vector<id> memory,
                 std::vector<int> values) {
        int e = 0;
        kernel = ciCreateKernelWithBinaryMTK(context, device, "ours", elf.data(), elf.size(), &e);
        TRY(e);
        u32 i = 0;
        for (id &m : memory)
            TRY(clSetKernelArg(kernel, i++, sizeof m, &m));
        for (int &v : values)
            TRY(clSetKernelArg(kernel, i++, sizeof v, &v));
        return true;
    }
    bool start() {
        const size_t one = 1;
        TRY(ciEnqueueNDRangeKernelMTK(queue, kernel, 1, &one, 0, nullptr, nullptr));
        TRY(clFinish(queue));
        return true;
    }
};

// mix:   out[i] = a[pick[i]] * 3 + (i ^ 7) on 32-bit words, one at a time
// lanes: out[i] = a[i] * 3 + 1000 on 16-bit lanes, 64 at a time
// Both run on the vector unit and are compared with the same sums on the CPU.
static bool arithmetic(const std::string &method, const std::vector<unsigned char> &elf) {
    constexpr int N = 4096, ROUNDS = 40;
    const bool lanes = method == "lanes";
    Vector vector;
    Buffer a(N * 4), at(N * 4), extra(4096), out(2 * N * 4);
    if (!vector.open())
        return false;
    id from = vector.import(a.fd, a.size, "a"), pick = vector.import(at.fd, at.size, "pick");
    id spare = vector.import(extra.fd, extra.size, "extra");
    id to = vector.import(out.fd, out.size, "out");
    if (!from || !pick || !spare || !to ||
        !vector.program(elf, {from, pick, spare, to}, {lanes ? N / 32 : N, 0, 0, 0, 0}))
        return false;
    uint64_t draw = uint64_t(now());
    size_t wrong = 0, spilled = 0;
    std::vector<double> times;
    for (int r = 0; r < ROUNDS; ++r) {
        std::vector<u32> x(N), index(N);
        for (int i = 0; i < N; ++i)
            x[i] = u32(mix(draw++)), index[i] = mix(draw++) % N;
        std::memcpy(a.lock(), x.data(), a.size), a.unlock();
        std::memcpy(at.lock(), index.data(), at.size), at.unlock();
        std::memset(out.lock(), 0x55, out.size), out.unlock();
        const double t = now();
        if (!vector.start())
            return false;
        times.push_back(now() - t);
        auto *y = reinterpret_cast<u32 *>(out.lock());
        for (int i = 0; i < N; ++i) {
            const u32 low = (x[i] * 3 + 1000) & 0xffff, high = (x[i] >> 16) * 3 + 1000;
            const u32 want = lanes ? high << 16 | low : x[index[i]] * 3 + u32(i ^ 7);
            wrong += y[i] != want, spilled += y[N + i] != 0x55555555;
        }
        out.unlock();
    }
    std::printf("%-8s our code on the vector unit: wrong words %zu of %d, written past the end %zu, "
                "median %.0f us for %d words\n",
                method.c_str(), wrong, N * ROUNDS, spilled, median(times), N);
    return !wrong && !spilled;
}

static bool trial(const std::string &method, const std::vector<unsigned char> &net,
                  const std::vector<unsigned char> &copier,
                  const std::vector<unsigned char> &steerer) {
    const bool in_place = method == "steer" || method == "address";
    Matrix ours, trusted;
    if (!ours.open(net) || !trusted.open(net))
        return false;
    // One more tile at the end, because the API sizes an INT4 input at twice its real length.
    Buffer bank(BANK * EXPERT + TILE), chosen(COUNT * EXPERT + TILE), copy(COUNT * EXPERT + TILE);
    Buffer x(ours.input * COUNT), y(ours.output), z(ours.output), at(4096), extra(4096);
    auto *w = reinterpret_cast<uint64_t *>(bank.lock());
    for (size_t i = 0; i < bank.size / 8; ++i)
        w[i] = mix(i);
    const std::vector<char> host(reinterpret_cast<char *>(w),
                                 reinterpret_cast<char *>(w) + BANK * EXPERT);
    bank.unlock();
    auto *f = reinterpret_cast<__fp16 *>(x.lock());
    for (size_t i = 0; i < x.size / 2; ++i)
        f[i] = (int(mix(i + (1ull << 40)) % 2001) - 1000) / 8000.0f;
    x.unlock();
    // In place, leave gaps between the first-bound experts so that every address is distinct.
    const size_t stride = 4 * EXPERT;
    if (!ours.bind(x, in_place ? bank : chosen, y, in_place ? stride : EXPERT) ||
        !trusted.bind(x, copy, z, EXPERT) || !ours.go())
        return false;
    Commands commands;
    if (in_place && !commands.find(stride))
        return false;
    Gather gather;
    Vector vector;
    if (method == "gather" && !gather.open(bank, at, chosen))
        return false;
    Graft graft;
    if (method == "graft" && !graft.open(bank, chosen, load("argmax.bin"), load("graft.bin")))
        return false;
    if (method == "batch" || method == "kernel" || method == "steer") {
        if (!vector.open())
            return false;
        id b = vector.import(bank.fd, BANK * EXPERT, "bank");
        id p = vector.import(at.fd, 4096, "pick"), q = vector.import(extra.fd, 4096, "extra");
        id to = method == "steer" ? vector.import(commands.fd, commands.size, "commands")
                                  : vector.import(chosen.fd, COUNT * EXPERT, "chosen");
        if (!b || !p || !q || !to)
            return false;
        std::memcpy(extra.lock(), commands.where.data(), 3 * COUNT * 4);
        extra.unlock();
        if (method == "batch" && !vector.record(b, to))
            return false;
        if (method == "kernel" &&
            !vector.program(copier, {b, p, q, to}, {COUNT, EXPERT / 4, 0, 0, 0}))
            return false;
        if (method == "steer" &&
            !vector.program(steerer, {b, p, q, to},
                            {COUNT, EXPERT >> 5, TILE >> 5, int(commands.base), BANK}))
            return false;
    }

    int pick[COUNT], serial = 0;
    uint64_t draw = uint64_t(now());
    auto choose = [&] {
        std::set<int> used;
        for (int &p : pick)
            while (!used.insert(p = int(mix(draw++) % BANK)).second) {
            }
        std::memcpy(at.lock(), pick, sizeof pick);
        at.unlock();
    };
    auto select = [&]() -> bool {
        if (method == "gather")
            TRY(NeuronExecution_compute(gather.run));
        if (method == "graft") {
            graft.write(pick);
            TRY(NeuronExecution_compute(graft.run));
        }
        if (method == "batch" && !vector.replay(pick))
            return false;
        if ((method == "kernel" || method == "steer") && !vector.start())
            return false;
        if (method == "steer")
            sync(commands.fd, DMA_BUF_SYNC_START), sync(commands.fd, DMA_BUF_SYNC_END);
        if (method == "address")
            commands.write(pick);
        // The driver runs its own copy of the command list and takes a new one only when a
        // setting changes. The two boost values mean the same to it otherwise.
        if (in_place)
            TRY(NeuronExecution_setBoostHint(ours.run, ++serial & 1 ? 99 : 100));
        return true;
    };

    std::vector<double> selecting, running, total, plain;
    for (int r = 0; r < 100; ++r) {
        const double t = now();
        if (!ours.go())
            return false;
        plain.push_back(now() - t);
    }
    for (int r = 0; r < 150; ++r) {
        choose();
        const double a = now();
        if (!select())
            return false;
        const double b = now();
        if (!ours.go())
            return false;
        selecting.push_back(b - a), running.push_back(now() - b), total.push_back(now() - a);
    }
    size_t bytes = 0, wrong_bytes = 0, experts = 0, wrong = 0;
    for (int r = 0; r < 40; ++r) {
        choose();
        if (!in_place)
            std::memset(chosen.lock(), 0x55, COUNT * EXPERT), chosen.unlock();
        std::memset(y.lock(), 0x55, y.size), y.unlock();
        if (!select())
            return false;
        if (!ours.go())
            return false;
        char *c = copy.lock(), *got = in_place ? nullptr : chosen.lock();
        for (size_t e = 0; e < COUNT; ++e) {
            const char *want = host.data() + pick[e] * EXPERT;
            std::memcpy(c + e * EXPERT, want, EXPERT);
            for (size_t i = 0; got && i < EXPERT; ++i)
                wrong_bytes += got[e * EXPERT + i] != want[i];
            bytes += got ? EXPERT : 0;
        }
        copy.unlock();
        if (got)
            chosen.unlock();
        if (!trusted.go())
            return false;
        const char *p = y.lock(), *q = z.lock();
        for (size_t e = 0, o = 0; e < COUNT; o += ours.outs[e++])
            ++experts, wrong += std::memcmp(p + o, q + o, REAL) != 0;
        y.unlock(), z.unlock();
    }
    if (FILE *o = std::fopen((method + ".out").c_str(), "wb")) {
        std::fwrite(pick, 4, COUNT, o);
        std::fwrite(x.lock(), 1, x.size, o), x.unlock();
        const char *p = y.lock();
        for (size_t e = 0, i = 0; e < COUNT; i += ours.outs[e++])
            std::fwrite(p + i, 1, REAL, o);
        y.unlock();
        std::fclose(o);
    }
    std::printf("%-8s select %.0f us, matrix run %.0f us, both median %.0f best %.0f us (n=%zu), "
                "unchanged run %.0f us\n",
                method.c_str(), median(selecting), median(running), median(total),
                *std::min_element(total.begin(), total.end()), total.size(), median(plain));
    if (in_place)
        std::printf("         nothing copied, wrong outputs %zu of %zu\n", wrong, experts);
    else
        std::printf("         wrong bytes %zu of %zu, wrong outputs %zu of %zu\n", wrong_bytes,
                    bytes, wrong, experts);
    return !wrong && !wrong_bytes;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2)
        return 2;
    bool good = true;
    for (int i = 1; i < argc; ++i)
        good &= argv[i] == std::string("mix") || argv[i] == std::string("lanes")
                    ? arithmetic(argv[i], load((std::string(argv[i]) + ".elf").c_str()))
                    : trial(argv[i], load("experts12.net"), load("select.elf"), load("steer.elf"));
    // Neither runtime releases everything cleanly. The process is done, so leave it to the kernel.
    std::fflush(stdout);
    _exit(!good);
}
