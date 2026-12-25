# header.stamp is the CAPTURE time of the images, not the publish time.
std_msgs/Header header
TrackedObstacle[] obstacles

# An empty obstacle list only means "clear" where the sector is visible.
bool front_visible
bool rear_visible
bool left_visible
bool right_visible
