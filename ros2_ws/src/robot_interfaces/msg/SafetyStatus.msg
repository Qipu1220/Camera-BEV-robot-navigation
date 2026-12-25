uint8 GO=0
uint8 SLOW=1
uint8 STOP=2

std_msgs/Header header
uint8 action
# Machine-readable reason, e.g. "OBSTACLE" or "PERCEPTION_STALE".
string reason
# Seconds until the safety margin is violated; -1 when nothing is predicted.
float32 time_to_collision
