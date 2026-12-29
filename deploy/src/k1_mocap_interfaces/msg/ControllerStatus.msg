std_msgs/Header header
string phase
int8 vendor_mode
bool hardware_enabled
bool state_fresh
bool reference_fresh
string backend
string fault
string notice
float32 inference_ms
float32 inference_graph_ms
float32 inference_p95_ms
float32 inference_max_ms
uint64 inference_over_20ms
uint64 inference_over_40ms
# Age of the applied target's mapped reference anchor; excludes physical sensor,
# smoothing and actuator delay. NaN when no Live target has been applied.
float32 total_latency_estimate_ms
float32 battery_percent
float32 battery_voltage
float32 battery_current
float32 battery_age_s
bool battery_fresh
string battery_notice
string feedback_notice
string<=64 contract_sha256
