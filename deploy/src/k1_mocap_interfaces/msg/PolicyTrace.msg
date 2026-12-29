# One inference submission and its disposition. Header stamps completion handling.
# Monotonic times are robot-local; feedback_age_ms uses DDS publication freshness,
# not a verified physical sensor capture time. Action arrays use training [-5,5].
std_msgs/Header header
uint64 sequence
uint64 generation
uint64 reference_sequence
float64 submitted_monotonic_s
float64 completed_monotonic_s
float32 feedback_age_ms
float32 worker_ms
float32 graph_ms
string phase
string outcome
bool has_result
uint64 dropped_traces
float32[50] observation
float32[22] previous_action
float32[288] history
float32[22] proposed_position
float32[22] commanded_position
float32[22] normalized_action
