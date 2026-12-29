// Read-only native telemetry: the installed ROS Python package lacks BatteryState.
#include <booster/robot/channel/channel_subscriber.hpp>
#include <booster/idl/b1/BatteryState.h>
#include <booster/third_party/nlohmann_json/json.hpp>
#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>
#include <sys/prctl.h>
#include <unistd.h>

volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto parent = static_cast<pid_t>(std::stol(argv[1]));
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) return 2;
    std::signal(SIGTERM, stop);
    std::signal(SIGINT, stop);
    booster::robot::ChannelFactory::Instance()->Init(0, "lo");
    booster::robot::ChannelSubscriber<booster_interface::msg::BatteryState> battery(
        "rt/battery_state", [](const void* data) {
            const auto& b = *static_cast<const booster_interface::msg::BatteryState*>(data);
            const auto now = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            std::cout << "BATTERY " << nlohmann::json({{"soc", b.soc()},
                {"voltage", b.voltage()}, {"current", b.current()},
                {"received_monotonic", now}}).dump() << std::endl;
        });
    battery.InitChannel();
    while (!stopped) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    battery.CloseChannel();
    return 0;
}
