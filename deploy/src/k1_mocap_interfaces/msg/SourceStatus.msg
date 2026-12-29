std_msgs/Header header
string message
string source_clock
float32 arrival_age_ms
# Relative to best observed source-clock/arrival offset, NOT absolute phone latency.
float32 arrival_delay_ms
float32 arrival_gap_ms
float32 retarget_ms
uint32 queued_frames
uint64 skipped_frames
uint64 worker_restarts
