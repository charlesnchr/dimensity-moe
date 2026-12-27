// Map what each APU device can run, and force a subset onto the vector unit.
//
// Prints, for every device the Neuron runtime exposes, which operations it will
// accept (NeuronModel_getSupportedOperationsForDevices), then compiles a few
// operations onto the vector device alone (NeuronCompilation_createForDevices)
// and executes them to prove they run there and to time them.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <string>
#include <vector>

#include <neuron/api/NeuronAdapter.h>

static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

// A model built for one operation, kept alive with the constant data it points at.
struct Case {
    const char *name;
    int op;
    std::function<NeuronModel *()> build;  // returns a finished model or nullptr
};

using OT = NeuronOperandType;
static OT t16(uint32_t r, const uint32_t *d) { return OT{NEURON_TENSOR_FLOAT16, r, d, 0.f, 0}; }
static OT t8(uint32_t r, const uint32_t *d) {
    return OT{NEURON_TENSOR_QUANT8_ASYMM_SIGNED, r, d, 0.05f, 0};
}
static OT ti32(uint32_t r, const uint32_t *d) { return OT{NEURON_TENSOR_INT32, r, d, 0.f, 0}; }
static OT tb8(uint32_t r, const uint32_t *d) { return OT{NEURON_TENSOR_BOOL8, r, d, 0.f, 0}; }
static OT s_i32() { return OT{NEURON_INT32, 0, nullptr, 0.f, 0}; }
static OT s_f16() { return OT{NEURON_FLOAT16, 0, nullptr, 0.f, 0}; }
static OT s_b() { return OT{NEURON_BOOL, 0, nullptr, 0.f, 0}; }

// Builders. Each adds operands/op, sets constants, identifies IO, finishes.
// Keep constant buffers alive until finish (NNAPI does not copy large values).

static NeuronModel *unary(int op) {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512};
    OT a = t16(2, d), o = t16(2, d);
    if (NeuronModel_addOperand(m, &a) || NeuronModel_addOperand(m, &o)) return nullptr;
    const uint32_t in[] = {0}, out[] = {1};
    if (NeuronModel_addOperation(m, (NeuronOperationType)op, 1, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, in, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *binary(int op) {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512};
    OT a = t16(2, d), b = t16(2, d), act = s_i32(), o = t16(2, d);
    for (OT *t : {&a, &b, &act, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const int32_t none = 0;
    if (NeuronModel_setOperandValue(m, 2, &none, sizeof none)) return nullptr;
    const uint32_t in[] = {0, 1, 2}, mi[] = {0, 1}, out[] = {3};
    if (NeuronModel_addOperation(m, (NeuronOperationType)op, 3, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static std::vector<uint8_t> zeros(size_t n) { return std::vector<uint8_t>(n, 0); }

// Element-wise builders sized to N elements, to measure sustained throughput.
static NeuronModel *mul_n(uint32_t N) {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, N};
    OT a = t16(2, d), b = t16(2, d), act = s_i32(), o = t16(2, d);
    for (OT *t : {&a, &b, &act, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const int32_t none = 0;
    if (NeuronModel_setOperandValue(m, 2, &none, sizeof none)) return nullptr;
    const uint32_t in[] = {0, 1, 2}, mi[] = {0, 1}, out[] = {3};
    if (NeuronModel_addOperation(m, NEURON_MUL, 3, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}
static NeuronModel *dequant_n(uint32_t N) {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, N};
    OT a = t8(2, d), o = t16(2, d);
    if (NeuronModel_addOperand(m, &a) || NeuronModel_addOperand(m, &o)) return nullptr;
    const uint32_t in[] = {0}, out[] = {1};
    if (NeuronModel_addOperation(m, NEURON_DEQUANTIZE, 1, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, in, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *fully_connected() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t in_d[] = {1, 512}, w_d[] = {512, 512}, b_d[] = {512}, o_d[] = {1, 512};
    OT in = t16(2, in_d), w = t16(2, w_d), b = t16(1, b_d), act = s_i32(), o = t16(2, o_d);
    for (OT *t : {&in, &w, &b, &act, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    static std::vector<uint8_t> wv = zeros(512 * 512 * 2), bv = zeros(512 * 2);
    const int32_t none = 0;
    if (NeuronModel_setOperandValue(m, 1, wv.data(), wv.size())) return nullptr;
    if (NeuronModel_setOperandValue(m, 2, bv.data(), bv.size())) return nullptr;
    if (NeuronModel_setOperandValue(m, 3, &none, sizeof none)) return nullptr;
    const uint32_t ins[] = {0, 1, 2, 3}, mi[] = {0}, out[] = {4};
    if (NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, ins, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *batch_matmul() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t a_d[] = {1, 8, 512}, b_d[] = {1, 512, 8}, o_d[] = {1, 8, 8};
    OT a = t16(3, a_d), b = t16(3, b_d), ax = s_b(), ay = s_b(), o = t16(3, o_d);
    for (OT *t : {&a, &b, &ax, &ay, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const bool f = false;
    if (NeuronModel_setOperandValue(m, 2, &f, 1) || NeuronModel_setOperandValue(m, 3, &f, 1))
        return nullptr;
    const uint32_t ins[] = {0, 1, 2, 3}, mi[] = {0, 1}, out[] = {4};
    if (NeuronModel_addOperation(m, NEURON_BATCH_MATMUL, 4, ins, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *gather() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t p_d[] = {48, 128}, i_d[] = {4}, o_d[] = {4, 128};
    OT p = t16(2, p_d), axis = s_i32(), idx = ti32(1, i_d), o = t16(2, o_d);
    for (OT *t : {&p, &axis, &idx, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const int32_t zero = 0;
    if (NeuronModel_setOperandValue(m, 1, &zero, sizeof zero)) return nullptr;
    const uint32_t ins[] = {0, 1, 2}, mi[] = {0, 2}, out[] = {3};
    if (NeuronModel_addOperation(m, NEURON_GATHER, 3, ins, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *dequantize() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512};
    OT a = t8(2, d), o = t16(2, d);
    if (NeuronModel_addOperand(m, &a) || NeuronModel_addOperand(m, &o)) return nullptr;
    const uint32_t in[] = {0}, out[] = {1};
    if (NeuronModel_addOperation(m, NEURON_DEQUANTIZE, 1, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, in, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *softmax() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512};
    OT a = t16(2, d), beta = s_f16(), o = t16(2, d);
    for (OT *t : {&a, &beta, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const uint16_t one = 0x3c00;  // 1.0 in fp16
    if (NeuronModel_setOperandValue(m, 1, &one, sizeof one)) return nullptr;
    const uint32_t in[] = {0, 1}, mi[] = {0}, out[] = {2};
    if (NeuronModel_addOperation(m, NEURON_SOFTMAX, 2, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *reshape() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512}, s_d[] = {2}, o_d[] = {8, 64};
    OT a = t16(2, d), shp = ti32(1, s_d), o = t16(2, o_d);
    for (OT *t : {&a, &shp, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const int32_t shape[] = {8, 64};
    if (NeuronModel_setOperandValue(m, 1, shape, sizeof shape)) return nullptr;
    const uint32_t in[] = {0, 1}, mi[] = {0}, out[] = {2};
    if (NeuronModel_addOperation(m, NEURON_RESHAPE, 2, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *concat() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 256}, o_d[] = {1, 512};
    OT a = t16(2, d), b = t16(2, d), axis = s_i32(), o = t16(2, o_d);
    for (OT *t : {&a, &b, &axis, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const int32_t one = 1;
    if (NeuronModel_setOperandValue(m, 2, &one, sizeof one)) return nullptr;
    const uint32_t in[] = {0, 1, 2}, mi[] = {0, 1}, out[] = {3};
    if (NeuronModel_addOperation(m, NEURON_CONCATENATION, 3, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *topk() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512}, o_d[] = {1, 8};
    OT a = t16(2, d), k = s_i32(), ov = t16(2, o_d), oi = ti32(2, o_d);
    for (OT *t : {&a, &k, &ov, &oi})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const int32_t kk = 8;
    if (NeuronModel_setOperandValue(m, 1, &kk, sizeof kk)) return nullptr;
    const uint32_t in[] = {0, 1}, mi[] = {0}, out[] = {2, 3};
    if (NeuronModel_addOperation(m, NEURON_TOPK_V2, 2, in, 2, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 1, mi, 2, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

static NeuronModel *select_op() {
    NeuronModel *m = nullptr;
    if (NeuronModel_create(&m)) return nullptr;
    const uint32_t d[] = {1, 512};
    OT c = tb8(2, d), a = t16(2, d), b = t16(2, d), o = t16(2, d);
    for (OT *t : {&c, &a, &b, &o})
        if (NeuronModel_addOperand(m, t)) return nullptr;
    const uint32_t in[] = {0, 1, 2}, out[] = {3};
    if (NeuronModel_addOperation(m, NEURON_SELECT, 3, in, 1, out)) return nullptr;
    if (NeuronModel_identifyInputsAndOutputs(m, 3, in, 1, out)) return nullptr;
    return NeuronModel_finish(m) ? nullptr : m;
}

int main(int, char **) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    uint32_t n = 0;
    if (Neuron_getDeviceCount(&n)) return std::printf("getDeviceCount failed\n"), 1;
    std::vector<NeuronDevice *> dev(n);
    std::vector<std::string> names(n);
    std::printf("devices (%u):", n);
    for (uint32_t i = 0; i < n; ++i) {
        Neuron_getDevice(i, &dev[i]);
        const char *nm = "?";
        NeuronDevice_getName(dev[i], &nm);
        names[i] = nm;
        std::printf(" [%u]%s", i, nm);
    }
    std::printf("\n\n");

    std::vector<Case> cases = {
        {"ADD", NEURON_ADD, [] { return binary(NEURON_ADD); }},
        {"MUL", NEURON_MUL, [] { return binary(NEURON_MUL); }},
        {"SUB", NEURON_SUB, [] { return binary(NEURON_SUB); }},
        {"DIV", NEURON_DIV, [] { return binary(NEURON_DIV); }},
        {"MAXIMUM", NEURON_MAXIMUM, [] { return binary(NEURON_MAXIMUM); }},
        {"POW", NEURON_POW, [] { return binary(NEURON_POW); }},
        {"LOGISTIC", NEURON_LOGISTIC, [] { return unary(NEURON_LOGISTIC); }},
        {"TANH", NEURON_TANH, [] { return unary(NEURON_TANH); }},
        {"RELU", NEURON_RELU, [] { return unary(NEURON_RELU); }},
        {"HARD_SWISH", NEURON_HARD_SWISH, [] { return unary(NEURON_HARD_SWISH); }},
        {"GELU", NEURON_GELU, [] { return unary(NEURON_GELU); }},
        {"RSQRT", NEURON_RSQRT, [] { return unary(NEURON_RSQRT); }},
        {"EXP", NEURON_EXP, [] { return unary(NEURON_EXP); }},
        {"ABS", NEURON_ABS, [] { return unary(NEURON_ABS); }},
        {"NEG", NEURON_NEG, [] { return unary(NEURON_NEG); }},
        {"SOFTMAX", NEURON_SOFTMAX, softmax},
        {"FULLY_CONNECTED", NEURON_FULLY_CONNECTED, fully_connected},
        {"BATCH_MATMUL", NEURON_BATCH_MATMUL, batch_matmul},
        {"GATHER", NEURON_GATHER, gather},
        {"DEQUANTIZE", NEURON_DEQUANTIZE, dequantize},
        {"RESHAPE", NEURON_RESHAPE, reshape},
        {"CONCATENATION", NEURON_CONCATENATION, concat},
        {"TOPK_V2", NEURON_TOPK_V2, topk},
        {"SELECT", NEURON_SELECT, select_op},
    };

    std::printf("support matrix (1=device accepts the op)\n");
    std::printf("%-18s", "op");
    for (auto &nm : names) std::printf(" %-10s", nm.c_str());
    std::printf("\n");
    for (auto &c : cases) {
        NeuronModel *m = c.build();
        std::printf("%-18s", c.name);
        if (!m) {
            std::printf("  (build failed)\n");
            continue;
        }
        for (uint32_t i = 0; i < n; ++i) {
            bool ok = false;
            const NeuronDevice *one[] = {dev[i]};
            int rc = NeuronModel_getSupportedOperationsForDevices(m, one, 1, &ok);
            std::printf(" %-10s", rc ? "err" : (ok ? "1" : "0"));
        }
        std::printf("\n");
        NeuronModel_free(m);
    }

    // Force a few onto the vector device alone and run them.
    int vec = -1;
    for (uint32_t i = 0; i < n; ++i)
        if (names[i].find("dsp") != std::string::npos || names[i].find("mvpu") != std::string::npos ||
            names[i].find("vpu") != std::string::npos)
            vec = (int)i;
    std::printf("\nvector device = %s\n", vec < 0 ? "(none found)" : names[vec].c_str());
    if (vec < 0) return 0;

    const NeuronDevice *one[] = {dev[vec]};
    // Force one model onto the vector device, run it, report placement and throughput.
    auto run_vec = [&](const char *name, NeuronModel *m, std::vector<uint32_t> ins,
                       std::vector<uint32_t> outs) {
        if (!m) return std::printf("  %-16s build failed\n", name), void();
        NeuronCompilation *c = nullptr;
        int rc = NeuronCompilation_createForDevices(m, one, 1, &c);
        if (rc || !c) {
            std::printf("  %-16s createForDevices rc=%d\n", name, rc);
            NeuronModel_free(m);
            return;
        }
        rc = NeuronCompilation_finish(c);
        if (rc) {
            std::printf("  %-16s not accepted by the vector unit (finish rc=%d)\n", name, rc);
            NeuronCompilation_free(c);
            NeuronModel_free(m);
            return;
        }
        NeuronExecution *e = nullptr;
        if (NeuronExecution_create(c, &e)) {
            std::printf("  %-16s exec-create failed\n", name);
            NeuronCompilation_free(c);
            NeuronModel_free(m);
            return;
        }
        std::vector<std::vector<uint8_t>> bufs;
        bool bind_ok = true;
        for (size_t i = 0; i < ins.size(); ++i) {
            bufs.push_back(zeros(ins[i]));
            if (NeuronExecution_setInput(e, (int)i, nullptr, bufs.back().data(), ins[i]))
                bind_ok = false;
        }
        for (size_t i = 0; i < outs.size(); ++i) {
            bufs.push_back(zeros(outs[i]));
            if (NeuronExecution_setOutput(e, (int)i, nullptr, bufs.back().data(), outs[i]))
                bind_ok = false;
        }
        double best = 1e18;
        int ran = 0;
        if (bind_ok)
            for (int i = 0; i < 20; ++i) {
                double t = now();
                if (NeuronExecution_compute(e) == NEURON_NO_ERROR) {
                    double dt = now() - t;
                    if (dt < best) best = dt;
                    ran++;
                }
            }
        double bytes = 0;
        for (uint32_t s : ins) bytes += s;
        for (uint32_t s : outs) bytes += s;
        if (!bind_ok)
            std::printf("  %-16s bind failed\n", name);
        else if (ran)
            std::printf("  %-16s best %6.0f us over %d   %.1f GB/s moved\n", name, best, ran,
                        bytes / best / 1e3);
        else
            std::printf("  %-16s placed but compute failed\n", name);
        NeuronExecution_free(e);
        NeuronCompilation_free(c);
        NeuronModel_free(m);
    };

    std::printf("small ops:\n");
    run_vec("MUL", binary(NEURON_MUL), {1024, 1024}, {1024});
    run_vec("TANH", unary(NEURON_TANH), {1024}, {1024});
    run_vec("EXP", unary(NEURON_EXP), {1024}, {1024});
    run_vec("SOFTMAX", softmax(), {1024}, {1024});
    run_vec("DEQUANTIZE", dequantize(), {512}, {1024});
    run_vec("CONCATENATION", concat(), {512, 512}, {1024});
    run_vec("GATHER", gather(), {12288, 16}, {1024});
    run_vec("LOGISTIC(MDLA)", unary(NEURON_LOGISTIC), {1024}, {1024});
    run_vec("FULLY_CONN(MDLA)", fully_connected(), {1024}, {1024});

    std::printf("\nDEQUANTIZE 1xN sweep (a dimension of 65536 is refused):\n");
    for (uint32_t N : {1u << 10, 1u << 12, 1u << 13, 1u << 14, 1u << 15, 1u << 16, 1u << 17,
                       1u << 18, 1u << 19, 1u << 20}) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "DEQUANT %uK", N >> 10);
        run_vec(nm, dequant_n(N), {N}, {2 * N});
    }
    std::printf("\nMUL 1xN sweep:\n");
    for (uint32_t N : {1u << 12, 1u << 14, 1u << 15, 1u << 16, 1u << 17, 1u << 18}) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "MUL %uK", N >> 10);
        run_vec(nm, mul_n(N), {2 * N, 2 * N}, {2 * N});
    }
    return 0;
}
