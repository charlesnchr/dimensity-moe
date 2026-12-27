// Run compiled networks on the phone and write their raw outputs.
// usage: run REPEATS [NETWORK INPUT OUTPUT]...
// INPUT and OUTPUT hold every model input or output back to back, at padded sizes.
// SHARED=1 places all inputs in one AHardwareBuffer, bound by offset without copies.
// SHARED=2 gives every input its own AHardwareBuffer. ONCE=1 binds weights only once,
// ONCE=2 binds nothing after the first call. FLIP=1 negates the FP16 activations in place
// before the last call, to show that the device reads current memory.
// FLUSH=0..3 is the Neuron cache hint. 3 skips the driver's flush of bound buffers,
// which is safe here because locking the buffer for the CPU already synchronises it.
// BOOST=0..100 sets the performance hint.
// PACKED=1 expands a short INPUT: one activation block, then 512 KiB weight tiles that
// are copied in turn into distinct 1 MiB weight inputs.
// A network that fails is reported and skipped, so one batch can hold many trials.
#include <algorithm>
#include <android/hardware_buffer.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <neuron/api/NeuronAdapter.h>
#include <string>
#include <vector>

static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static std::vector<char> load(const char *path) {
    std::vector<char> data;
    if (FILE *f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END);
        data.resize(std::ftell(f));
        std::rewind(f);
        if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        std::fclose(f);
    }
    return data;
}
#define TRY(call)                                                                                  \
    if (int rc = (call)) {                                                                         \
        std::printf("%s FAIL %s rc=%d\n", net, #call, rc);                                         \
        goto done;                                                                                 \
    }

struct Shared {
    AHardwareBuffer *buffer = nullptr;
    NeuronMemory *memory = nullptr;
    bool make(size_t bytes, const char *fill) {
        AHardwareBuffer_Desc d{};
        d.width = bytes;
        d.height = d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                  AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        void *at = nullptr;
        if (AHardwareBuffer_allocate(&d, &buffer) ||
            AHardwareBuffer_lock(buffer, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &at))
            return false;
        if (fill) std::memcpy(at, fill, bytes);
        AHardwareBuffer_unlock(buffer, nullptr);
        return NeuronMemory_createFromAHardwareBuffer(buffer, &memory) == 0;
    }
    ~Shared() {
        if (memory) NeuronMemory_free(memory);
        if (buffer) AHardwareBuffer_release(buffer);
    }
};

static void trial(const char *net, const char *source, const char *out, int repeats) {
    NeuronModel *model = nullptr;
    NeuronCompilation *comp = nullptr;
    NeuronExecution *run = nullptr;
    size_t osize = 0, total_in = 0;
    std::vector<size_t> sizes, outs;
    std::vector<char> blob = load(net), in = load(source), result;
    std::vector<std::unique_ptr<Shared>> from;
    Shared to;
    const int once = std::getenv("ONCE") ? std::atoi(std::getenv("ONCE")) : 0;
    const char *boost = std::getenv("BOOST");
    const int shared = std::getenv("SHARED") ? std::atoi(std::getenv("SHARED")) : 0;
    std::vector<double> times;
    double total = 0, start = now(), setup = 0, bind = 0, first = 0;
    TRY(NeuronModel_restoreFromCompiledNetwork(&model, &comp, blob.data(), blob.size()));
    for (size_t n; NeuronCompilation_getInputPaddedSize(comp, sizes.size(), &n) == 0; total_in += n)
        sizes.push_back(n);
    for (size_t n; NeuronCompilation_getOutputPaddedSize(comp, outs.size(), &n) == 0; osize += n)
        outs.push_back(n);
    TRY(NeuronExecution_create(comp, &run));
    if (boost) TRY(NeuronExecution_setBoostHint(run, std::atoi(boost)));
    setup = now() - start;
    if (std::getenv("PACKED") && !sizes.empty() && in.size() > sizes[0]) {
        constexpr size_t tile = 512 << 10;
        const size_t tiles = (in.size() - sizes[0]) / tile;
        std::vector<char> full(total_in);
        size_t at = 0, next = 0;
        for (size_t n : sizes) {
            const bool weight = n > sizes[0];
            std::memcpy(&full[at], &in[weight ? sizes[0] + next++ % tiles * tile : 0],
                        weight ? tile : n);
            at += n;
        }
        in = std::move(full);
    }
    if (sizes.empty() || in.size() != total_in) {
        std::printf("%s FAIL input file has %zu bytes, expected %zu\n", net, in.size(), total_in);
        goto done;
    }
    result.assign(osize, 0x55);
    if (const char *flush = std::getenv("FLUSH"))
        TRY(NeuronExecution_setCacheFlushHint(run, std::atoi(flush)));
    if (shared) {
        bool good = to.make(osize, nullptr);
        size_t at = 0;
        for (size_t k = 0; good && k < (shared == 1 ? 1 : sizes.size()); at += sizes[k++]) {
            from.push_back(std::make_unique<Shared>());
            good = from.back()->make(shared == 1 ? total_in : sizes[k], in.data() + at);
        }
        if (!good) {
            std::printf("%s FAIL shared memory\n", net);
            goto done;
        }
    }
    for (int i = 0; i < repeats; ++i) {
        if (shared && i == repeats - 1 && std::getenv("FLIP")) {
            size_t where = 0;
            for (size_t k = 0; k < sizes.size(); where += sizes[k++]) {
                if (sizes[k] > sizes[0]) continue;
                AHardwareBuffer *b = from[shared == 1 ? 0 : k]->buffer;
                void *raw = nullptr;
                AHardwareBuffer_lock(b, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                            AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                     -1, nullptr, &raw);
                auto *v = reinterpret_cast<uint16_t *>(static_cast<char *>(raw) +
                                                       (shared == 1 ? where : 0));
                for (size_t j = 0; j < sizes[k] / 2; ++j) v[j] ^= 0x8000;
                AHardwareBuffer_unlock(b, nullptr);
            }
        }
        // MT6993 keeps the first host pointer unless both pointers are bound again.
        const double began = now();
        size_t at = 0;
        for (size_t k = 0; k < sizes.size(); at += sizes[k++]) {
            if (i && (once == 2 || (once && sizes[k] > sizes[0]))) continue;
            if (shared) {
                TRY(NeuronExecution_setInputFromMemory(run, k, nullptr,
                                                       from[shared == 1 ? 0 : k]->memory,
                                                       shared == 1 ? at : 0, sizes[k]));
            } else {
                TRY(NeuronExecution_setInput(run, k, nullptr, in.data() + at, sizes[k]));
            }
        }
        at = 0;
        for (size_t k = 0; k < outs.size() && !(i && once == 2); at += outs[k++])
            if (shared) {
                TRY(NeuronExecution_setOutputFromMemory(run, k, nullptr, to.memory, at, outs[k]));
            } else {
                TRY(NeuronExecution_setOutput(run, k, nullptr, result.data() + at, outs[k]));
            }
        (i ? bind : first) += now() - began;
        double t = now();
        TRY(NeuronExecution_compute(run));
        t = now() - t;
        total += t;
        times.push_back(t);
        if (total > 8e5) break;
    }
    if (shared) {
        void *at = nullptr;
        AHardwareBuffer_lock(to.buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &at);
        std::memcpy(result.data(), at, osize);
        AHardwareBuffer_unlock(to.buffer, nullptr);
    }
    std::sort(times.begin(), times.end());
    if (FILE *f = std::fopen(out, "wb")) {
        std::fwrite(result.data(), 1, result.size(), f);
        std::fclose(f);
    }
    std::printf("%s OK in=%zu out=%zu setup=%.0fus best=%.0fus median=%.0fus mean=%.0fus first_bind=%.0fus rebind=%.0fus n=%zu\n", net, total_in, osize,
                setup, times[0], times[times.size() / 2], total / times.size(),
                first, bind / std::max<size_t>(1, times.size() - 1), times.size());
done:
    if (run) NeuronExecution_free(run);
    if (comp) NeuronCompilation_free(comp);
    if (model) NeuronModel_free(model);
    std::fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 5 || (argc - 2) % 3) return 2;
    NeuronRuntimeVersion v{};
    Neuron_getVersion(&v);
    std::printf("Neuron %u.%u.%u\n", v.major, v.minor, v.patch);
    for (int i = 2; i + 2 < argc; i += 3)
        trial(argv[i], argv[i + 1], argv[i + 2], std::atoi(argv[1]));
}
