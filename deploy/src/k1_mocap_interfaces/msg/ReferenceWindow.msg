# Schema 2: eight future 50 Hz frames; nominal reference anchor delay 400 ms.
# stamp is window publication time in robot clock, not physical capture time.
# source_age_s is mapped source age of the newest requested frame (about 240 ms).
std_msgs/Header header
uint32 schema_version
string<=64 session_id
uint64 sequence
string<=64 contract_sha256
float32 source_age_s
float32[400] state
float32[2744] privileged_state
