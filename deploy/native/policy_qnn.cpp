// Direct FP32 QNN GPU implementation of the policy C ABI.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "QnnInterface.h"
#include "GPU/QnnGpuCommon.h"
#include "GPU/QnnGpuGraph.h"
#include "QnnTypeMacros.hpp"
#include "QnnWrapperUtils.hpp"

namespace {
using namespace qnn_wrapper_api;
using Compose = ModelError_t (*)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE,
    Qnn_ContextHandle_t, const GraphConfigInfo_t**, uint32_t, GraphInfoPtr_t**,
    uint32_t*, bool, QnnLog_Callback_t, QnnLog_Level_t);
using FreeInfo = ModelError_t (*)(GraphInfoPtr_t**, uint32_t);
thread_local std::string error;

std::string last_dlerror(const char* fallback) {
    const char* msg = dlerror();
    return msg ? std::string(msg) : std::string(fallback);
}

void check(uint64_t code, const char* operation) {
    if (code) throw std::runtime_error(std::string(operation) + ": " + std::to_string(code));
}

void log_error(const char* format, QnnLog_Level_t, uint64_t, va_list args) {
    vfprintf(stderr, format, args);
}

struct Library {
    void* handle = nullptr;

    Library() = default;
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() { if (handle) dlclose(handle); }

    void open(const char* path) {
        if (!path || !*path) throw std::runtime_error("Empty shared library path");
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(last_dlerror("dlopen failed"));
    }

    template<class T> T symbol(const char* name) const {
        auto address = dlsym(handle, name);
        if (!address) throw std::runtime_error(last_dlerror(name));
        return reinterpret_cast<T>(address);
    }
};

struct Runtime {
    Library library;
    QNN_INTERFACE_VER_TYPE api = QNN_INTERFACE_VER_TYPE_INIT;
    Qnn_BackendHandle_t backend = nullptr;
    Qnn_ContextHandle_t context = nullptr;
    Qnn_LogHandle_t logger = nullptr;

    Runtime() = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    void open(const char* path) {
        library.open(path);
        const QnnInterface_t** providers = nullptr;
        uint32_t count = 0;
        check(library.symbol<decltype(&QnnInterface_getProviders)>("QnnInterface_getProviders")(
                &providers, &count), "QnnInterface_getProviders");
        for (uint32_t i = 0; i < count; ++i) {
            const auto& provider = *providers[i];
            const auto& version = provider.apiVersion.coreApiVersion;
            if (provider.backendId == QNN_BACKEND_ID_GPU && version.major == QNN_API_VERSION_MAJOR &&
                version.minor >= QNN_API_VERSION_MINOR) {
                api = provider.QNN_INTERFACE_VER_NAME;
                break;
            }
        }
        if (!api.logCreate) throw std::runtime_error("Compatible QNN GPU provider unavailable");
        check(api.logCreate(log_error, QNN_LOG_LEVEL_ERROR, &logger), "logCreate");
        check(api.backendCreate(logger, nullptr, &backend), "backendCreate");
        check(api.contextCreate(backend, nullptr, nullptr, &context), "contextCreate");
    }

    ~Runtime() {
        if (context) api.contextFree(context, nullptr);
        if (backend) api.backendFree(backend);
        if (logger) api.logFree(logger);
    }
};

using Buffers = std::map<std::string, std::vector<float>>;
struct Model {
    const Runtime& runtime;
    GraphInfoPtr_t* graphs = nullptr;
    uint32_t count = 0;
    FreeInfo free_info = nullptr;
    Buffers inputs, outputs;

    explicit Model(const Runtime& runtime) : runtime(runtime) {}
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() { if (graphs && free_info) free_info(&graphs, count); }

    static void bind(Qnn_Tensor_t* tensors, uint32_t count, Buffers& buffers) {
        for (uint32_t i = 0; i < count; ++i) {
            auto& tensor = tensors[i];
            if (QNN_TENSOR_GET_DATA_TYPE(tensor) != QNN_DATATYPE_FLOAT_32)
                throw std::runtime_error("Expected FP32 graph IO");
            size_t size = 1;
            for (uint32_t d = 0; d < QNN_TENSOR_GET_RANK(tensor); ++d)
                size *= QNN_TENSOR_GET_DIMENSIONS(tensor)[d];
            auto& buffer = buffers[QNN_TENSOR_GET_NAME(tensor)];
            buffer.resize(size);
            QNN_TENSOR_SET_MEM_TYPE(tensor, QNN_TENSORMEMTYPE_RAW);
            Qnn_ClientBuffer_t client{buffer.data(), static_cast<uint32_t>(size * sizeof(float))};
            QNN_TENSOR_SET_CLIENT_BUF(tensor, client);
        }
    }

    void open(const Library& library, const char* name) {
        free_info = library.symbol<FreeInfo>("QnnModel_freeGraphsInfo");
        QnnGpuGraph_CustomConfig_t gpu = QNN_GPU_GRAPH_CUSTOM_CONFIG_INIT;
        gpu.precision = QNN_GPU_PRECISION_FP32;
        QnnGraph_Config_t config = QNN_GRAPH_CONFIG_INIT;
        config.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        config.customConfig = &gpu;
        const QnnGraph_Config_t* configs[] = {&config, nullptr};
        GraphConfigInfo_t graph_config{const_cast<char*>(name), configs};
        const GraphConfigInfo_t* graph_configs[] = {&graph_config};
        check(library.symbol<Compose>("QnnModel_composeGraphs")(runtime.backend, runtime.api,
              runtime.context, graph_configs, 1, &graphs, &count, false, log_error,
              QNN_LOG_LEVEL_ERROR), "composeGraphs");
        if (count != 1) throw std::runtime_error("Expected exactly one graph");
        auto& graph = *graphs[0];
        check(runtime.api.graphFinalize(graph.graph, nullptr, nullptr), "graphFinalize");
        bind(graph.inputTensors, graph.numInputTensors, inputs);
        bind(graph.outputTensors, graph.numOutputTensors, outputs);
    }

    float* input(const char* name, size_t size) {
        auto& buffer = inputs.at(name);
        if (buffer.size() != size) throw std::runtime_error(std::string("Unexpected dimensions: ") + name);
        return buffer.data();
    }

    const float* output(size_t size) const {
        if (outputs.size() != 1 || outputs.begin()->second.size() != size)
            throw std::runtime_error("Unexpected graph output dimensions");
        return outputs.begin()->second.data();
    }

    void execute() const {
        const auto& graph = *graphs[0];
        check(runtime.api.graphExecute(graph.graph, graph.inputTensors, graph.numInputTensors,
              graph.outputTensors, graph.numOutputTensors, nullptr, nullptr), "graphExecute");
    }
};

constexpr size_t reference_size = 8 * 50, privileged_size = 8 * 343, latent_size = 256;
constexpr size_t state_size = 50, action_size = 22, history_size = 288;

struct Policy {
    Library actor_library, encoder_library;
    Runtime runtime;
    Model encoder{runtime}, actor{runtime};
    float *reference = nullptr, *privileged = nullptr, *actor_latent = nullptr;
    float *state = nullptr, *previous = nullptr, *history = nullptr;
    const float *latent = nullptr, *action = nullptr;
    bool reference_valid = false;
    uint64_t encoder_runs = 0;

    void open(const char* actor_path, const char* encoder_path, const char* backend_path) {
        runtime.open(backend_path);
        actor_library.open(actor_path);
        encoder_library.open(encoder_path);
        encoder.open(encoder_library, "encoder");
        actor.open(actor_library, "actor");
        if (encoder.inputs.size() != 2 || actor.inputs.size() != 4)
            throw std::runtime_error("Unexpected graph inputs");
        reference = encoder.input("state", reference_size);
        privileged = encoder.input("privileged", privileged_size);
        latent = encoder.output(latent_size);
        actor_latent = actor.input("latent", latent_size);
        state = actor.input("state", state_size);
        previous = actor.input("last_action", action_size);
        history = actor.input("history", history_size);
        action = actor.output(action_size);
    }

    void run(const float* measured, const float* last_action, const float* measured_history,
             const float* ref, const float* priv, float* result) {
        if (!reference_valid || std::memcmp(ref, reference, reference_size * sizeof(float)) ||
            std::memcmp(priv, privileged, privileged_size * sizeof(float))) {
            reference_valid = false;
            std::copy_n(ref, reference_size, reference);
            std::copy_n(priv, privileged_size, privileged);
            encoder.execute();
            if (!std::all_of(latent, latent + latent_size, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Nonfinite QNN encoder output");
            std::copy_n(latent, latent_size, actor_latent);
            reference_valid = true;
            ++encoder_runs;
        }
        std::copy_n(measured, state_size, state);
        std::copy_n(last_action, action_size, previous);
        std::copy_n(measured_history, history_size, history);
        actor.execute();
        std::copy_n(action, action_size, result);
    }
};
}  // namespace

extern "C" {
const char* k1_error() { return error.c_str(); }
const char* k1_version() { return "qnn-gpu-fp32"; }

void* k1_create(const char* actor, const char* encoder, const char* plugin, const char* backend, int threads) {
    try {
        if (!actor || !encoder || !backend || !*backend || (plugin && *plugin) || threads != 1)
            throw std::runtime_error("Direct QNN GPU requires actor, encoder, backend library, and threads=1");
        auto policy = std::make_unique<Policy>();
        policy->open(actor, encoder, backend);
        return policy.release();
    } catch (const std::exception& exc) {
        error = exc.what();
        return nullptr;
    }
}

int k1_run(void* policy, const float* state, const float* previous, const float* history,
           const float* reference, const float* privileged, float* output) {
    try {
        if (!policy) throw std::runtime_error("Null policy handle");
        static_cast<Policy*>(policy)->run(state, previous, history, reference, privileged, output);
        return 0;
    } catch (const std::exception& exc) {
        error = exc.what();
        return -1;
    }
}

uint64_t k1_encoder_runs(void* policy) {
    return policy ? static_cast<Policy*>(policy)->encoder_runs : 0;
}

void k1_destroy(void* policy) { delete static_cast<Policy*>(policy); }
}
