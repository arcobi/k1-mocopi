# Arrays use the manifest's canonical per-limb 22-joint order.
std_msgs/Header header
float32[22] position
float32[22] velocity
# Quaternion is w,x,y,z; gyro is body-frame radians/second.
float32[4] orientation_wxyz
float32[3] gyro
