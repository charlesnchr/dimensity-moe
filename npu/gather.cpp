// Compile GATHER on the phone, where the vector-unit kernels live, and time it.
// It copies COUNT blocks of 512 KiB out of a bank of BANK blocks chosen at run time.
#include <algorithm>
#include <android/hardware_buffer.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <neuron/api/NeuronAdapter.h>
#include <vector>

static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
#define TRY(call)                                                                                  \
    if (int rc = (call)) return std::printf("FAIL %s rc=%d\n", #call, rc), 1;

struct Buffer {
    AHardwareBuffer *raw = nullptr;
    NeuronMemory *memory = nullptr;
    explicit Buffer(uint32_t bytes) {
        AHardwareBuffer_Desc d{};
        d.width = bytes;
        d.height = d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                  AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        if (!AHardwareBuffer_allocate(&d, &raw))
            NeuronMemory_createFromAHardwareBuffer(raw, &memory);
    }
    void *lock() {
        void *p = nullptr;
        AHardwareBuffer_lock(raw, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                      AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &p);
        return p;
    }
    void unlock() { AHardwareBuffer_unlock(raw, nullptr); }
};

static int trial(uint32_t bank, uint32_t count) {
    constexpr uint32_t rows = 1024, cols = 512, block = rows * cols;
    NeuronModel *m = nullptr;
    TRY(NeuronModel_create(&m));
    uint32_t in_dims[] = {bank, rows, cols}, at_dims[] = {count}, out_dims[] = {count, rows, cols};
    NeuronOperandType data{NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 3, in_dims, 0.05f, 0};
    NeuronOperandType axis{NEURON_INT32, 0, nullptr, 0, 0};
    NeuronOperandType index{NEURON_TENSOR_INT32, 1, at_dims, 0, 0};
    NeuronOperandType result{NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 3, out_dims, 0.05f, 0};
    for (auto *t : {&data, &axis, &index, &result}) TRY(NeuronModel_addOperand(m, t));
    const int32_t zero = 0;
    TRY(NeuronModel_setOperandValue(m, 1, &zero, sizeof zero));
    const uint32_t ins[] = {0, 1, 2}, outs[] = {3}, model_ins[] = {0, 2};
    TRY(NeuronModel_addOperation(m, NEURON_GATHER, 3, ins, 1, outs));
    TRY(NeuronModel_identifyInputsAndOutputs(m, 2, model_ins, 1, outs));
    TRY(NeuronModel_finish(m));
    uint32_t devices = 0;
    TRY(Neuron_getDeviceCount(&devices));
    for (uint32_t i = 0; i < devices; ++i) {
        NeuronDevice *d = nullptr;
        const char *name = nullptr;
        bool ok = false;
        Neuron_getDevice(i, &d);
        NeuronDevice_getName(d, &name);
        const NeuronDevice *list[] = {d};
        int rc = NeuronModel_getSupportedOperationsForDevices(m, list, 1, &ok);
        std::printf("  %s supports gather: %d (rc=%d)\n", name, ok, rc);
    }
    NeuronCompilation *c = nullptr;
    TRY(NeuronCompilation_create(m, &c));
    const double start = now();
    TRY(NeuronCompilation_finish(c));
    std::printf("  compiled in %.0f ms\n", (now() - start) / 1e3);
    Buffer from(bank * block), at(256), to(count * block);
    auto *p = static_cast<uint8_t *>(from.lock());
    uint32_t v = 1;
    for (uint32_t i = 0; i < bank * block; i += 4) {
        v = v * 1664525 + 1013904223;
        std::memcpy(p + i, &v, 4);
    }
    from.unlock();
    NeuronExecution *run = nullptr;
    TRY(NeuronExecution_create(c, &run));
    TRY(NeuronExecution_setCacheFlushHint(run, 3));
    TRY(NeuronExecution_setInputFromMemory(run, 0, nullptr, from.memory, 0, bank * block));
    TRY(NeuronExecution_setInputFromMemory(run, 1, nullptr, at.memory, 0, count * 4));
    TRY(NeuronExecution_setOutputFromMemory(run, 0, nullptr, to.memory, 0, count * block));
    std::vector<double> times;
    int wrong = 0;
    for (int i = 0; i < 40; ++i) {
        std::vector<int32_t> pick(count);
        for (uint32_t k = 0; k < count; ++k) pick[k] = (i * 7 + k * 5) % bank;
        std::memcpy(at.lock(), pick.data(), count * 4);
        at.unlock();
        const double t = now();
        TRY(NeuronExecution_compute(run));
        times.push_back(now() - t);
        if (i % 8 == 0) {
            auto *a = static_cast<uint8_t *>(to.lock()), *b = static_cast<uint8_t *>(from.lock());
            for (uint32_t k = 0; k < count; ++k)
                wrong += std::memcmp(a + k * block, b + pick[k] * block, block) != 0;
            to.unlock();
            from.unlock();
        }
    }
    std::sort(times.begin(), times.end());
    std::printf("  bank %u, %u blocks: best %.0f us, median %.0f us, %.1f GB/s, wrong blocks %d\n",
                bank, count, times[0], times[20], count * block / times[20] / 1e3, wrong);
    return 0;
}

int main() {
    for (uint32_t count : {1u, 6u, 18u}) {
        std::printf("gather %u of 48\n", count);
        trial(48, count);
        std::fflush(stdout);
    }
}
