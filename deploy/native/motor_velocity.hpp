// Motor-local encoder feedback. No ROS, SDK, heap allocation or I/O.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace k1 {
enum class VelocityStatus : int { invalid = -1, seeded = 0, ready = 1, gap = 2 };

template<std::size_t Axes> class EncoderVelocity {
public:
    EncoderVelocity(double cutoff_hz, uint64_t period_ns, uint64_t maximum_gap_ns)
        : cutoff_(cutoff_hz), period_(period_ns), maximum_gap_(maximum_gap_ns) {
        configured_ = std::isfinite(cutoff_) && cutoff_ > 0 && period_ > 0 &&
            maximum_gap_ >= period_ && cutoff_*double(period_)*1e-9 < .5;
        nominal_alpha_ = configured_ ? alpha(double(period_)*1e-9) : 0;
    }
    void reset() noexcept {
        seeded_ = false;
        status_ = VelocityStatus::seeded;
        velocity_.fill(0);
    }
    VelocityStatus observe(uint64_t capture_ns, const std::array<double, Axes>& position) noexcept {
        if (!configured_) return reject(VelocityStatus::invalid);
        for (double q : position) if (!std::isfinite(q)) return reject(VelocityStatus::invalid);
        if (!seeded_) {
            previous_ = position;
            timestamp_ = capture_ns;
            seeded_ = true;
            return status_ = VelocityStatus::seeded;
        }
        if (capture_ns <= timestamp_) return reject(VelocityStatus::invalid);
        const uint64_t elapsed = capture_ns-timestamp_;
        if (elapsed > maximum_gap_) {
            previous_ = position;
            timestamp_ = capture_ns;
            return status_ = VelocityStatus::gap;
        }
        const double dt = double(elapsed)*1e-9;
        const double weight = elapsed == period_ ? nominal_alpha_ : alpha(dt);
        std::array<double, Axes> next;
        for (std::size_t i=0; i<Axes; ++i) {
            next[i] = velocity_[i] + weight*((position[i]-previous_[i])/dt-velocity_[i]);
            if (!std::isfinite(next[i])) return reject(VelocityStatus::invalid);
        }
        velocity_ = next;
        previous_ = position;
        timestamp_ = capture_ns;
        return status_ = VelocityStatus::ready;
    }
    const std::array<double, Axes>& velocity() const noexcept { return velocity_; }
    VelocityStatus status() const noexcept { return status_; }
private:
    double alpha(double dt) const noexcept { return -std::expm1(-6.2831853071795864769*cutoff_*dt); }
    VelocityStatus reject(VelocityStatus status) noexcept {
        return status_ = status;
    }
    double cutoff_, nominal_alpha_ = 0;
    uint64_t period_, maximum_gap_, timestamp_ = 0;
    bool configured_ = false, seeded_ = false;
    VelocityStatus status_ = VelocityStatus::seeded;
    std::array<double, Axes> previous_{}, velocity_{};
};
} // namespace k1
