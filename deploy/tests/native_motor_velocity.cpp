#include "motor_velocity.hpp"
#include <cassert>
#include <cstdlib>
#include <limits>
#include <new>
static unsigned allocations = 0;
void* operator new(std::size_t n) { ++allocations; if (auto p=std::malloc(n)) return p; throw std::bad_alloc(); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
int main() {
    using k1::VelocityStatus;
    k1::EncoderVelocity<2> estimator(40.0, 2000000, 20000000);
    std::array<double,2> q{0,0};
    const auto before=allocations;
    assert(estimator.observe(0,q)==VelocityStatus::seeded);
    for (uint64_t i=1; i<=10000; ++i) {
        q={double(i)*.002, -double(i)*.004};
        assert(estimator.observe(i*2000000,q)==VelocityStatus::ready);
    }
    assert(allocations==before);
    assert(std::abs(estimator.velocity()[0]-1)<1e-9);
    assert(std::abs(estimator.velocity()[1]+2)<1e-9);
    assert(estimator.observe(20000000000,q)==VelocityStatus::invalid);
    assert(std::abs(estimator.velocity()[0]-1)<1e-9);
    assert(estimator.observe(20002000000,q)==VelocityStatus::ready);
    estimator.reset();
    assert(estimator.observe(10,q)==VelocityStatus::seeded);
    q[0]=std::numeric_limits<double>::quiet_NaN();
    assert(estimator.observe(2000010,q)==VelocityStatus::invalid);
    q[0]=0;
    assert(estimator.observe(4000010,q)==VelocityStatus::ready);
    estimator.reset();
    assert(estimator.observe(0,q)==VelocityStatus::seeded);
    assert(estimator.observe(20000001,q)==VelocityStatus::gap);
    assert(estimator.observe(22000001,q)==VelocityStatus::ready);
    estimator.reset();
    assert(estimator.observe(UINT64_MAX-2000000,q)==VelocityStatus::seeded);
    assert(estimator.observe(UINT64_MAX,q)==VelocityStatus::ready);
    assert(estimator.observe(0,q)==VelocityStatus::invalid);
    k1::EncoderVelocity<2> bad(250,2000000,20000000);
    assert(bad.observe(0,q)==VelocityStatus::invalid);
}
