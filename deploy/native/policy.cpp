// Native ORT policy runner with optional QNN execution provider.
#include <onnxruntime_cxx_api.h>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
thread_local std::string error;
std::mutex registration;
std::string registered;

Ort::Env& ort_env() {
    static auto* instance = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "k1-ufo-native");
    return *instance;
}

struct Policy {
    Ort::Session actor{nullptr}, encoder{nullptr};
    Ort::Value latent{nullptr};
    std::vector<int64_t> latent_shape;
    std::array<float, 400> cached_reference{};
    std::array<float, 2744> cached_privileged{};
    uint64_t encoder_runs = 0;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Policy(const char* actor_path, const char* encoder_path, const char* plugin,
           const char* backend, int threads) {
        if (!actor_path || !encoder_path)
            throw std::runtime_error("Actor and encoder model paths are required");
        auto& env = ort_env();
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (plugin && *plugin) {
            if (!backend || !*backend)
                throw std::runtime_error("QNN plugin requires an explicit backend library path");
            std::lock_guard<std::mutex> lock(registration);
            if (registered.empty()) {
                env.RegisterExecutionProviderLibrary("QNNExecutionProvider", plugin);
                registered = plugin;
            } else if (registered != plugin) {
                throw std::runtime_error("Cannot change QNN plugin within one worker process");
            }
            auto devices = env.GetEpDevices();
            std::vector<Ort::ConstEpDevice> qnn;
            std::string exposed;
            for (auto device : devices) {
                exposed += std::string(device.EpName()) + ";";
                if (std::string(device.EpName()) == "QNNExecutionProvider") qnn.push_back(device);
            }
            if (qnn.empty())
                throw std::runtime_error("QNN plugin exposed no execution devices; enumerated: " + exposed);
            std::unordered_map<std::string, std::string> settings{{"backend_path", backend}};
            if (std::string(backend).find("Htp") != std::string::npos)
                settings["htp_performance_mode"] = "burst";
            options.AppendExecutionProvider_V2(env, qnn, settings);
            options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        }
        actor = Ort::Session(env, actor_path, options);
        encoder = Ort::Session(env, encoder_path, options);
    }

    Ort::Value tensor(float* data, size_t size, int64_t rows, int64_t columns) {
        std::array<int64_t, 2> shape{rows, columns};
        return Ort::Value::CreateTensor<float>(memory, data, size, shape.data(), shape.size());
    }

    void run(float* state, float* previous, float* history, float* reference,
             float* privileged, float* output) {
        if (!latent || std::memcmp(reference, cached_reference.data(), sizeof(cached_reference)) != 0 ||
            std::memcmp(privileged, cached_privileged.data(), sizeof(cached_privileged)) != 0) {
            std::array<Ort::Value, 2> ref{tensor(reference, 400, 8, 50), tensor(privileged, 2744, 8, 343)};
            const char* ref_names[]{"state", "privileged"};
            const char* latent_name[]{"latent"};
            auto encoded = encoder.Run(Ort::RunOptions{nullptr}, ref_names, ref.data(), 2, latent_name, 1);
            latent = std::move(encoded[0]);
            latent_shape = latent.GetTensorTypeAndShapeInfo().GetShape();
            std::memcpy(cached_reference.data(), reference, sizeof(cached_reference));
            std::memcpy(cached_privileged.data(), privileged, sizeof(cached_privileged));
            ++encoder_runs;
        }
        auto latent_view = Ort::Value::CreateTensor<float>(
            memory, latent.GetTensorMutableData<float>(),
            latent.GetTensorTypeAndShapeInfo().GetElementCount(),
            latent_shape.data(), latent_shape.size());
        std::array<Ort::Value, 4> inputs{
            tensor(state, 50, 1, 50), tensor(previous, 22, 1, 22),
            tensor(history, 288, 1, 288), std::move(latent_view)};
        const char* names[]{"state", "last_action", "history", "latent"};
        const char* output_name[]{"action"};
        auto action = actor.Run(Ort::RunOptions{nullptr}, names, inputs.data(), 4, output_name, 1);
        if (action[0].GetTensorTypeAndShapeInfo().GetElementCount() != 22)
            throw std::runtime_error("Actor output differs from 22-joint contract");
        std::memcpy(output, action[0].GetTensorData<float>(), 22 * sizeof(float));
    }
};
}  // namespace

extern "C" {
const char* k1_error() { return error.c_str(); }
const char* k1_version() { return OrtGetApiBase()->GetVersionString(); }

void* k1_create(const char* actor, const char* encoder, const char* plugin, const char* backend, int threads) {
    try { return new Policy(actor, encoder, plugin, backend, threads); }
    catch (const std::exception& exc) { error = exc.what(); return nullptr; }
}

int k1_run(void* policy, float* state, float* previous, float* history, float* reference,
           float* privileged, float* action) {
    try {
        if (!policy) throw std::runtime_error("Null policy handle");
        static_cast<Policy*>(policy)->run(state, previous, history, reference, privileged, action);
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
