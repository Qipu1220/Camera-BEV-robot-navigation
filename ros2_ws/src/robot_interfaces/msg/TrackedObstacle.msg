# One tracked obstacle, approximated by a circle on the ground plane.
uint8 UNKNOWN=0
uint8 PERSON=1
uint8 FORKLIFT=2
uint8 PALLET=3

# Circles that cover the same object share an id. 0 = not tracked, zero velocity.
uint32 id
uint8 class_id
float32 confidence
# Centre in the frame of the enclosing array (metres).
float32 x
float32 y
# Velocity over ground, expressed in the same axes (m/s).
float32 vx
float32 vy
float32 radius
