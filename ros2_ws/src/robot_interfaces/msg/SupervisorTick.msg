# One decision of the safety supervisor with everything it was based on, so that it
# can be repeated offline. The input topics alone do not tell which messages the
# supervisor had at that moment, or how old it thought they were.
std_msgs/Header header
# Counts decisions; a jump means that ticks were lost or the supervisor restarted.
uint64 sequence
# Monotonic time of the decision (seconds); only differences are meaningful.
float64 now
SupervisorConfig config

# Inputs. An input that was never received has *_received false. Ages in seconds;
# infinity means that the stamp was in the future.
bool command_received
float64 command_linear
float64 command_angular
float64 command_age
bool odometry_received
float64 odometry_linear
float64 odometry_angular
float64 odometry_age
bool perception_received
TrackedObstacleArray perception
float64 perception_age

# State before the decision: monotonic time of the last stop, if it still matters.
bool has_last_stop
float64 last_stop

# The decision. Action values are those of SafetyStatus.
uint8 action
string reason
float64 output_linear
float64 output_angular
# -1 when nothing is predicted.
float64 time_to_collision
