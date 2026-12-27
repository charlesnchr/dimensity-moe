"""Drive MediaTek's Neuron compiler on the host, without LiteRT.

Builds small graphs through the public Neuron C API and returns the compiled
network, so one parameter can be varied at a time and the outputs compared.
"""

import ctypes as C
import os
from pathlib import Path

import ai_edge_litert_sdk_mediatek as sdk
import numpy as np

FLOAT32, INT32 = 0, 1
T_FLOAT32, T_INT32, T_QUANT8 = 3, 4, 5
T_FLOAT16, T_QUANT8_SIGNED = 8, 14
T_QUANT4_SYMM = 9005
ADD, FULLY_CONNECTED, LOGISTIC, MUL, RELU = 0, 9, 14, 18, 19


class OperandType(C.Structure):
    _fields_ = [
        ("type", C.c_int32),
        ("rank", C.c_uint32),
        ("dims", C.POINTER(C.c_uint32)),
        ("scale", C.c_float),
        ("zero", C.c_int32),
    ]


def library(version="v9_0_3"):
    root = Path(sdk.__file__).parent / "data" / version / "host/lib"
    C.CDLL(str(root / "libc++.so.1"), mode=C.RTLD_GLOBAL)
    return C.CDLL(str(root / "libneuron_adapter.so"))


class Model:
    def __init__(self, lib):
        self.lib, self.keep, self.count = lib, [], 0
        self.model = C.c_void_p()
        self.call("NeuronModel_create", C.byref(self.model))

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with {code}")

    def operand(self, kind, shape=(), data=None, scale=0.0, zero=0):
        dims = (C.c_uint32 * len(shape))(*shape)
        spec = OperandType(
            kind, len(shape), C.cast(dims, C.POINTER(C.c_uint32)), scale, zero
        )
        self.keep.append(dims)
        self.call("NeuronModel_addOperand", self.model, C.byref(spec))
        index, self.count = self.count, self.count + 1
        if data is not None:
            data = np.ascontiguousarray(data)
            self.keep.append(data)
            self.call(
                "NeuronModel_setOperandValue",
                self.model,
                C.c_int32(index),
                data.ctypes.data_as(C.c_void_p),
                C.c_size_t(data.nbytes),
            )
        return index

    def scalar(self, value):
        return self.operand(INT32, (), np.array([value], np.int32))

    def op(self, code, inputs, outputs):
        a, b = (
            (C.c_uint32 * len(inputs))(*inputs),
            (C.c_uint32 * len(outputs))(*outputs),
        )
        self.call(
            "NeuronModel_addOperation",
            self.model,
            C.c_int32(code),
            C.c_uint32(len(inputs)),
            a,
            C.c_uint32(len(outputs)),
            b,
        )

    def finish(self, inputs, outputs, relax=True, native=False):
        a, b = (
            (C.c_uint32 * len(inputs))(*inputs),
            (C.c_uint32 * len(outputs))(*outputs),
        )
        self.call(
            "NeuronModel_identifyInputsAndOutputs",
            self.model,
            C.c_uint32(len(inputs)),
            a,
            C.c_uint32(len(outputs)),
            b,
        )
        if relax:
            self.call(
                "NeuronModel_relaxComputationFloat32toFloat16",
                self.model,
                C.c_bool(True),
            )
        if native:
            # Exchange buffers in the hardware's own FP16 and packed INT4 formats.
            self.call("NeuronModel_suppressInputConversion", self.model, C.c_bool(True))
            self.call(
                "NeuronModel_suppressOutputConversion", self.model, C.c_bool(True)
            )
        self.call("NeuronModel_finish", self.model)

    def compile(self, options="", creation=""):
        """`options` is parsed strictly. `creation` accepts unknown flags silently."""
        comp = C.c_void_p()
        self.call(
            "NeuronCompilation_createWithOptions",
            self.model,
            C.byref(comp),
            creation.encode(),
        )
        if options:
            self.call("NeuronCompilation_setOptimizationString", comp, options.encode())
        self.call("NeuronCompilation_finish", comp)
        size = C.c_size_t()
        self.call("NeuronCompilation_getCompiledNetworkSize", comp, C.byref(size))
        out = C.create_string_buffer(size.value)
        self.call("NeuronCompilation_storeCompiledNetwork", comp, out, size)
        self.sizes = []
        value = C.c_size_t()
        while not self.lib.NeuronCompilation_getInputPaddedSize(
            comp, C.c_int32(len(self.sizes)), C.byref(value)
        ):
            self.sizes.append(value.value)
        self.lib.NeuronCompilation_free(comp)
        return out.raw


def set_target(directory, platform="mt6993"):
    """The adapter reads these when a compilation is created."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    os.environ["MTKNN_ADAPTER_DLA_PLATFORM"] = platform
    os.environ["MTKNN_ADAPTER_DLA_DIR"] = str(directory)
