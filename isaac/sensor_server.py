"""Isaac Sim as a sensor: poses in; LiDAR scan, camera images and true BEV grid out.

Runs in the Python of Isaac Sim, not in the ROS 2 workspace, and uses standard
messages only. `scenario_runner --isaac` owns the robot and the actors; each
`sim/scene` it sends is answered with data that carries the stamp of that scene.
"""

import argparse
import array
import collections
import math
import pathlib
import sys

from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--environment",
                    default="/Isaac/Environments/Simple_Warehouse/full_warehouse.usd")
parser.add_argument("--origin", type=float, nargs=3, default=(-18.0, 2.0, 0.0),
                    metavar=("X", "Y", "YAW"), help="odometry frame in the warehouse")
parser.add_argument("--ready-file", type=pathlib.Path, default="/tmp/ready")
args, _ = parser.parse_known_args()
args.ready_file.unlink(missing_ok=True)

# Nobody looks at the viewport; rendering it would only slow the cameras down.
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting",
                     "disable_viewport_updates": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402

app_utils.enable_extension("isaacsim.ros2.bridge")
app.update()

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import rclpy  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image, LaserScan  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

sys.path.insert(0, "/repo/ros2_ws/src/scenario_runner")
from scenario_runner import bev, cameras, lidar  # noqa: E402

LIDAR_HEIGHT = 0.2
# Collision shapes between these heights count as occupied: above the floor and its
# markings, up to what a robot with cameras at 1 m could hit.
BEV_HEIGHTS = (0.05, 1.5)
PERSON = "1"  # TrackedObstacle.PERSON, sent as the marker namespace
PERSON_ASSET = "/Isaac/People/Characters/Reallusion/Worker/Worker.usd"
PERSON_YAW = 90.0  # the model faces -Y; its marker faces +X, degrees
FAR_BELOW = -100.0
# The renderer works on several frames at once: the image read after a step shows the
# poses that were set this many steps earlier. Measured with Isaac Sim 6.3.0.
RENDER_DELAY = 4


def set_pose(prim, x, y, z, yaw):
    """Set the pose of a prim that has only the operations written here."""
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw)))


def yaw_of(q):
    return 2.0 * math.atan2(q.z, q.w)


class Warehouse:
    def __init__(self, environment, origin):
        self.stage = omni.usd.get_context().get_stage()
        self.assets = get_assets_root_path()
        # Everything the runner sends is relative to this prim.
        self.odom = UsdGeom.Xform.Define(self.stage, "/World/odom").GetPrim()
        set_pose(self.odom, origin[0], origin[1], 0.0, origin[2])
        self.origin = origin
        self.pose = (0.0, 0.0, 0.0)
        room = self.stage.DefinePrim("/World/warehouse", "Xform")
        room.GetReferences().AddReference(self.assets + environment)
        self._add_missing_colliders(room)
        UsdLux.DomeLight.Define(self.stage, "/World/light").CreateIntensityAttr(300.0)

        self.robot = UsdGeom.Xform.Define(self.stage, "/World/odom/robot").GetPrim()
        self.cameras = {name: self._add_camera(name) for name in cameras.MOUNTS}
        self.actors = {}
        self.discs = []  # (x, y, radius) of the actors shown, in the odometry frame
        # Loading the first person stops the simulator, so do it before the start.
        person = Marker(ns=PERSON, id=-1)
        person.scale.x = person.scale.y = 0.6
        person.scale.z = 1.8
        self.update([person])

    @staticmethod
    def _add_missing_colliders(room):
        """Let the LiDAR and the BEV grid find every mesh that the cameras see."""
        # Prims inside an instance cannot be edited.
        while instances := [p for p in Usd.PrimRange(room) if p.IsInstance()]:
            for prim in instances:
                prim.SetInstanceable(False)
        for prim in list(Usd.PrimRange(room)):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Imageable(prim)
            if (mesh.ComputeVisibility() != UsdGeom.Tokens.invisible
                    and mesh.ComputePurpose() in (UsdGeom.Tokens.default_,
                                                  UsdGeom.Tokens.render)):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)

    def _add_camera(self, name):
        x, y, yaw = cameras.MOUNTS[name]
        path = f"/World/odom/robot/camera_{name}"
        camera = RtxCamera(path)
        prim = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
        # Pinhole with the intrinsics of cameras.py; apertures are in the same unit
        # as the focal length, so only their ratio matters.
        prim.GetFocalLengthAttr().Set(cameras.FOCAL / 10)
        prim.GetHorizontalApertureAttr().Set(cameras.WIDTH / 10)
        prim.GetVerticalApertureAttr().Set(cameras.HEIGHT / 10)
        prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
        # A USD camera looks along -Z with +Y up.
        c, s = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(cameras.PITCH), math.sin(cameras.PITCH)
        matrix = Gf.Matrix4d(s, -c, 0, 0,
                             c * sp, s * sp, cp, 0,
                             -c * cp, -s * cp, sp, 0,
                             x, y, cameras.MOUNT_HEIGHT, 1)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="mount").Set(matrix)
        return CameraSensor(camera, resolution=(cameras.HEIGHT, cameras.WIDTH),
                            annotators=["rgb"])

    def _add_actor(self, path, marker):
        """A kinematic cylinder that the LiDAR hits; a person is drawn as a worker."""
        root = UsdGeom.Xform.Define(self.stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)
        body = UsdGeom.Cylinder.Define(self.stage, f"{path}/body")
        body.CreateAxisAttr("Z")
        body.CreateRadiusAttr(marker.scale.x / 2)
        body.CreateHeightAttr(marker.scale.z)
        body.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.30, 0.15)])
        body.AddTranslateOp().Set(Gf.Vec3d(0, 0, marker.scale.z / 2))
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        if marker.ns == PERSON:
            UsdGeom.Imageable(body).MakeInvisible()
            # A reference does not convert units, and this asset is in centimetres.
            unit = UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(self.assets + PERSON_ASSET))
            scaled = UsdGeom.Xform.Define(self.stage, f"{path}/worker")
            scaled.AddRotateZOp().Set(PERSON_YAW)
            scaled.AddScaleOp().Set(Gf.Vec3f(unit))
            worker = self.stage.DefinePrim(f"{path}/worker/model", "Xform")
            worker.GetReferences().AddReference(self.assets + PERSON_ASSET)
        return root

    def update(self, markers):
        """Move the robot and show exactly the actors in `markers`."""
        shown = set()
        self.discs = []
        for m in markers:
            p = m.pose.position
            yaw = yaw_of(m.pose.orientation)
            if m.ns == "robot":
                set_pose(self.robot, p.x, p.y, 0.0, yaw)
                self.pose = (p.x, p.y, yaw)
                continue
            # The size is part of the key, because ids are reused between scenarios.
            key = f"a{m.id % 1000}_{m.ns}_{round(m.scale.x * 100)}_{round(m.scale.z * 100)}"
            if key not in self.actors:
                self.actors[key] = self._add_actor(f"/World/odom/{key}", m)
            set_pose(self.actors[key], p.x, p.y, 0.0, yaw)
            shown.add(key)
            self.discs.append((p.x, p.y, m.scale.x / 2))
        for key in self.actors.keys() - shown:
            set_pose(self.actors[key], 0.0, 0.0, FAR_BELOW, 0.0)

    def scan(self):
        """Cast the beams of lidar.py against the collision shapes."""
        ox, oy, oyaw = self.origin
        x, y, yaw = self.pose
        start = (ox + math.cos(oyaw) * x - math.sin(oyaw) * y,
                 oy + math.sin(oyaw) * x + math.cos(oyaw) * y, LIDAR_HEIGHT)
        query = get_physx_scene_query_interface()
        ranges = array.array("f")
        for angle in lidar.ANGLES + yaw + oyaw:
            hit = query.raycast_closest(
                start, (math.cos(angle), math.sin(angle), 0.0), lidar.MAX_RANGE)
            ranges.append(hit["distance"] if hit["hit"] else math.inf)
        return ranges

    def _building_hits_box(self, x, y, half):
        """Whether the building, not an actor, touches a square of the odometry frame."""
        ox, oy, oyaw = self.origin
        low, high = BEV_HEIGHTS
        found = False

        def report(hit):
            nonlocal found
            found = not hit.collision.startswith("/World/odom/")
            return not found  # stop at the first one

        get_physx_scene_query_interface().overlap_box(
            carb.Float3(half, half, (high - low) / 2),
            carb.Float3(ox + math.cos(oyaw) * x - math.sin(oyaw) * y,
                        oy + math.sin(oyaw) * x + math.cos(oyaw) * y, (low + high) / 2),
            carb.Float4(0.0, 0.0, math.sin(oyaw / 2), math.cos(oyaw / 2)),
            report, False)
        return found

    def rasterise_building(self):
        """Prepare `bev_grid`; needs running physics."""
        static = bev.StaticLayer(self._building_hits_box)
        if not static.occupied.any():
            raise RuntimeError("no collision shapes of the building were found")
        self.ground_truth = bev.GroundTruth(static)

    def bev_grid(self):
        """Return the true grid around the robot, see bev.py."""
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        discs = [(c * (ax - x) + s * (ay - y), -s * (ax - x) + c * (ay - y), radius)
                 for ax, ay, radius in self.discs]
        return self.ground_truth.grid(discs, self.pose)

    def images(self):
        """Return the latest image of each camera, or None while the renderer warms up."""
        images = {}
        for name, sensor in self.cameras.items():
            data, _ = sensor.get_data("rgb")
            if data is None:
                return None
            images[name] = data.numpy()
        return images


def main():
    simulation = SimulationContext(stage_units_in_meters=1.0)
    warehouse = Warehouse(args.environment, args.origin)
    warehouse.update([])
    app.update()
    simulation.initialize_physics()
    simulation.play()

    # The first run compiles the shaders, which takes minutes.
    while app.is_running() and warehouse.images() is None:
        simulation.step(render=True)
    warehouse.rasterise_building()

    rclpy.init()
    node = rclpy.create_node("isaac_sim")
    scan_pub = node.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
    bev_pub = node.create_publisher(OccupancyGrid, "sim/bev", qos_profile_sensor_data)
    image_pubs = {
        name: node.create_publisher(Image, f"camera/{name}/image", qos_profile_sensor_data)
        for name in cameras.MOUNTS}
    latest = []  # only the newest scene matters
    node.create_subscription(MarkerArray, "sim/scene",
                             lambda msg: latest.__setitem__(slice(None), [msg]), 1)
    args.ready_file.touch()
    node.get_logger().info("ready")

    def publish_scan(stamp):
        scan = LaserScan(
            angle_min=float(lidar.ANGLES[0]), angle_max=float(lidar.ANGLES[-1]),
            angle_increment=2 * math.pi / lidar.BEAMS,
            range_min=0.0, range_max=lidar.MAX_RANGE)
        scan.header.stamp = stamp
        scan.header.frame_id = "lidar"
        scan.ranges = warehouse.scan()
        scan_pub.publish(scan)

    def publish_bev(stamp):
        msg = OccupancyGrid()
        msg.header.stamp = msg.info.map_load_time = stamp
        msg.header.frame_id = "base_link"
        msg.info.resolution = bev.RESOLUTION
        msg.info.width = msg.info.height = bev.CELLS
        msg.info.origin.position.x = msg.info.origin.position.y = -bev.HALF_SIZE
        msg.info.origin.orientation.w = 1.0
        # The message runs along x first, the grid along y.
        msg.data = array.array("b", warehouse.bev_grid().T.tobytes())
        bev_pub.publish(msg)

    def publish_images(stamp, lost):
        for name, pixels in warehouse.images().items():
            if name in lost:
                continue
            msg = Image(height=cameras.HEIGHT, width=cameras.WIDTH, encoding="rgb8",
                        step=cameras.WIDTH * 3)
            msg.header.stamp = stamp
            msg.header.frame_id = f"camera_{name}"
            msg.data = array.array("B", np.ascontiguousarray(pixels).tobytes())
            image_pubs[name].publish(msg)

    # Stamp and lost cameras of the scene set before each step; None when the step
    # brought no new one.
    # Rendering never pauses, so scenes in flight always come out.
    in_flight = collections.deque([None] * RENDER_DELAY)
    while app.is_running():
        rclpy.spin_once(node, timeout_sec=0.0)
        scene = None
        if latest:
            markers = latest.pop().markers
            scene = markers[0].header.stamp, markers[0].text.split()
            warehouse.update(markers)
        in_flight.append(scene)
        simulation.step(render=True)
        if scene:
            publish_scan(scene[0])
            publish_bev(scene[0])
        if shown := in_flight.popleft():
            publish_images(*shown)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
