// C ABI for offline simulation/replay of the same motor-local implementation.
#include "motor_velocity.hpp"
#include <algorithm>
#include <new>
using Estimator = k1::EncoderVelocity<22>;
extern "C" {
unsigned k1_velocity_abi() { return 1; }
void* k1_velocity_create(double cutoff) {
    if (!std::isfinite(cutoff) || cutoff <= 0 || cutoff >= 250) return nullptr;
    return new(std::nothrow) Estimator(cutoff, 2000000, 20000000);
}
int k1_velocity_observe(void* handle, uint64_t capture_ns, const double* position, double* velocity) {
    if (!handle || !position || !velocity) return -1;
    auto& estimator = *static_cast<Estimator*>(handle);
    std::array<double,22> sample;
    std::copy_n(position,22,sample.begin());
    const auto status = estimator.observe(capture_ns,sample);
    std::copy(estimator.velocity().begin(),estimator.velocity().end(),velocity);
    return static_cast<int>(status);
}
void k1_velocity_reset(void* handle) { if (handle) static_cast<Estimator*>(handle)->reset(); }
void k1_velocity_destroy(void* handle) { delete static_cast<Estimator*>(handle); }
}
