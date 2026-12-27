// Small helpers around the Neuron C API, shared by the phone programs that build graphs.
#pragma once
#include <android/hardware_buffer.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <linux/dma-buf.h>
#include <list>
#include <neuron/api/NeuronAdapter.h>
#include <set>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

using u32 = uint32_t;
using half = __fp16;
using Shape = std::vector<u32>;
constexpr int F16 = NEURON_TENSOR_FLOAT16, I8 = NEURON_TENSOR_QUANT8_SYMM, I4 = NEURON_EXT_TENSOR_QUANT4_SYMM,
              I32 = NEURON_TENSOR_INT32;
#define TRY(call)                                                                                  \
    if (int rc = (call)) {                                                                         \
        std::printf("FAIL %s rc=%d\n", #call, rc);                                                 \
        std::fflush(stdout);                                                                       \
        _exit(1);                                                                                  \
    }

inline double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
inline size_t product(const Shape &s) {
    size_t n = 1;
    for (u32 d : s)
        n *= d;
    return n;
}
template <class T> std::vector<T> load(const std::string &path, size_t n) {
    std::vector<T> v(n);
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f || std::fread(v.data(), sizeof(T), n, f) != n || std::fgetc(f) != EOF)
        std::printf("FAIL %s does not hold %zu values\n", path.c_str(), n), _exit(1);
    std::fclose(f);
    return v;
}

// Our open dma-bufs whose name contains `text`.
inline std::set<int> dmabufs(const char *text) {
    std::set<int> found;
    DIR *d = opendir("/proc/self/fd");
    while (dirent *e = readdir(d)) {
        char t[256];
        const ssize_t n = readlinkat(dirfd(d), e->d_name, t, 255);
        if (n > 0 && (t[n] = 0, std::strstr(t, text)))
            found.insert(std::atoi(e->d_name));
    }
    closedir(d);
    return found;
}
inline void sync(int fd, uint64_t flags) {
    dma_buf_sync s{flags | DMA_BUF_SYNC_RW};
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

struct Buffer {
    AHardwareBuffer *raw = nullptr;
    NeuronMemory *memory = nullptr;
    size_t size;
    explicit Buffer(size_t bytes) : size(bytes) {
        AHardwareBuffer_Desc d{};
        d.width = bytes;
        d.height = d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                  AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        TRY(AHardwareBuffer_allocate(&d, &raw));
        TRY(NeuronMemory_createFromAHardwareBuffer(raw, &memory));
    }
    char *lock() {
        void *p = nullptr;
        TRY(AHardwareBuffer_lock(raw, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                 -1, nullptr, &p));
        return static_cast<char *>(p);
    }
    void unlock() { AHardwareBuffer_unlock(raw, nullptr); }
    // Give a locked buffer back to the phone. No network may be bound to it, see `Shared::let_go`.
    void give_back() { unlock(), NeuronMemory_free(memory), AHardwareBuffer_release(raw), memory = nullptr, raw = nullptr; }
    void put(const void *from, size_t bytes, size_t at = 0) { std::memcpy(lock() + at, from, bytes), unlock(); }
    void get(void *to, size_t bytes, size_t at = 0) { std::memcpy(to, lock() + at, bytes), unlock(); }
};

struct Graph {
    NeuronModel *model = nullptr;
    u32 count = 0;
    std::list<std::vector<char>> kept; // Neuron reads constants when it compiles.
    std::vector<Shape> shapes;
    std::vector<int> operations;
    Shape inputs, outputs;
    // With CUT=N in the environment, a graph ends after N operations, for a profile. LIST prints them. See profile.py.
    struct Cut {};
    size_t last = std::getenv("CUT") ? std::atoi(std::getenv("CUT")) : 0;
    std::set<u32> used;
    Shape made;
    Graph() { TRY(NeuronModel_create(&model)); }
    u32 tensor(int type, Shape dims, float scale = 0) {
        NeuronOperandType t{type, u32(dims.size()), dims.data(), scale, 0};
        TRY(NeuronModel_addOperand(model, &t));
        shapes.push_back(dims);
        return count++;
    }
    u32 real(Shape dims) { return tensor(F16, dims); }
    template <class T> u32 constant(int type, Shape dims, const std::vector<T> &v, float scale = 0) {
        const u32 i = tensor(type, dims, scale);
        auto *raw = reinterpret_cast<const char *>(v.data());
        kept.emplace_back(raw, raw + v.size() * sizeof(T));
        TRY(NeuronModel_setOperandValue(model, i, kept.back().data(), kept.back().size()));
        return i;
    }
    u32 integer(int32_t v) { return constant<int32_t>(NEURON_INT32, {}, {v}); }
    u32 integers(std::vector<int32_t> v) { return constant(I32, {u32(v.size())}, v); }
    u32 flag(bool v) { return constant<char>(NEURON_BOOL, {}, {char(v)}); }
    u32 fill(Shape dims, float v) { return constant(F16, dims, std::vector<half>(product(dims), half(v))); }
    void op(int code, Shape in, Shape out) {
        TRY(NeuronModel_addOperation(model, NeuronOperationType(code), in.size(), in.data(), out.size(), out.data()));
        operations.push_back(code);
        if (std::getenv("LIST")) {
            std::printf("%zu %d", operations.size(), code);
            for (u32 i : in)
                if (!shapes[i].empty()) {
                    std::printf(" ");
                    for (u32 d : shapes[i])
                        std::printf("%s%u", d == shapes[i][0] && &d == &shapes[i][0] ? "" : "x", d);
                }
            std::printf(" ->");
            for (u32 d : shapes[out[0]])
                std::printf(" %u", d);
            std::printf("\n");
        }
        used.insert(in.begin(), in.end()), made.insert(made.end(), out.begin(), out.end());
        if (operations.size() == last)
            throw Cut();
    }
    u32 both(int code, u32 a, u32 b, Shape dims) {
        const u32 y = real(dims);
        op(code, {a, b, integer(0)}, {y});
        return y;
    }
    u32 each(int code, u32 a) {
        const u32 y = real(shapes[a]);
        op(code, {a}, {y});
        return y;
    }
    u32 mul(u32 a, u32 b) { return both(NEURON_MUL, a, b, shapes[a]); }
    u32 add(u32 a, u32 b) { return both(NEURON_ADD, a, b, shapes[a]); }
    u32 sigmoid(u32 a) { return each(NEURON_LOGISTIC, a); }
    u32 silu(u32 a) { return mul(a, sigmoid(a)); }
    u32 dense(u32 x, u32 weights, u32 rows, const u32 *shift = nullptr) {
        const u32 bias = shift ? *shift : constant(F16, {rows}, std::vector<half>(rows)), y = real({shapes[x][0], rows});
        op(NEURON_FULLY_CONNECTED, {x, weights, bias, integer(0)}, {y});
        return y;
    }
    u32 reshape(u32 a, Shape dims) {
        const u32 y = real(dims);
        op(NEURON_RESHAPE, {a, integers(std::vector<int32_t>(dims.begin(), dims.end()))}, {y});
        return y;
    }
    // Take `size` entries of one axis from `first`.
    u32 cut(u32 a, u32 axis, u32 first, u32 size) {
        Shape dims = shapes[a];
        std::vector<int32_t> begin(dims.size()), length(dims.begin(), dims.end());
        begin[axis] = first, length[axis] = dims[axis] = size;
        const u32 y = real(dims);
        op(NEURON_SLICE, {a, integers(begin), integers(length)}, {y});
        return y;
    }
    u32 join(Shape parts, u32 axis) {
        Shape dims = shapes[parts[0]], in = parts;
        dims[axis] = 0;
        for (u32 p : parts)
            dims[axis] += shapes[p][axis];
        in.push_back(integer(int(axis)));
        const u32 y = real(dims);
        op(NEURON_CONCATENATION, in, {y});
        return y;
    }
    u32 turn(u32 a, std::vector<int32_t> order) {
        Shape dims;
        for (int i : order)
            dims.push_back(shapes[a][i]);
        const u32 y = real(dims);
        op(NEURON_TRANSPOSE, {a, integers(order)}, {y});
        return y;
    }
    u32 matmul(u32 a, u32 b, bool turned = false) {
        Shape dims = shapes[a];
        dims.back() = shapes[b][shapes[b].size() - (turned ? 2 : 1)];
        const u32 y = real(dims);
        op(NEURON_BATCH_MATMUL, {a, b, flag(false), flag(turned)}, {y});
        return y;
    }
    void finish() {
        TRY(NeuronModel_identifyInputsAndOutputs(model, inputs.size(), inputs.data(), outputs.size(), outputs.data()));
        TRY(NeuronModel_suppressInputConversion(model, true));
        TRY(NeuronModel_suppressOutputConversion(model, true));
        TRY(NeuronModel_finish(model));
    }
    // Print which operations each unit refuses.
    void support() {
        u32 n = 0;
        TRY(Neuron_getDeviceCount(&n));
        for (u32 d = 0; d < n; ++d) {
            NeuronDevice *device = nullptr;
            const char *name = nullptr;
            TRY(Neuron_getDevice(d, &device));
            TRY(NeuronDevice_getName(device, &name));
            std::vector<char> ok(operations.size());
            const int rc = NeuronModel_getSupportedOperationsForDevices(model, &device, 1, reinterpret_cast<bool *>(ok.data()));
            std::printf("%s rc=%d refuses:", name, rc);
            for (size_t i = 0; i < ok.size(); ++i)
                if (!ok[i])
                    std::printf(" %zu:%d", i, operations[i]);
            std::printf(" (of %zu)\n", ok.size());
        }
    }
    // With `options`, for example "--mdla3-wt-pruned", constant weights are stored in the Huffman format of huffman.py.
    std::vector<char> compile(double *took = nullptr, const char *options = nullptr) {
        NeuronCompilation *c = nullptr;
        TRY(NeuronCompilation_create(model, &c));
        TRY(NeuronCompilation_setPreference(c, NEURON_PREFER_TURBO_BOOST));
        if (options)
            TRY(NeuronCompilation_setOptimizationString(c, options));
        const double start = now();
        TRY(NeuronCompilation_finish(c));
        size_t n = 0;
        TRY(NeuronCompilation_getCompiledNetworkSize(c, &n));
        std::vector<char> net(n);
        TRY(NeuronCompilation_storeCompiledNetwork(c, net.data(), n));
        if (took)
            *took = now() - start;
        return net;
    }
};
