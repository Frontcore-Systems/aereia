"""Distance from every rotor to the ground along its axis, from the batched rays of MuJoCo Warp."""
import mujoco_warp
import warp as wp
from mujoco_warp._src.types import vec6f


@wp.kernel
def aim_rays(qpos: wp.array2d(dtype=float), hubs: wp.array(dtype=wp.vec3), drones: int, nq: int,
             start: wp.array2d(dtype=wp.vec3), way: wp.array2d(dtype=wp.vec3)):
    """
    Point one ray from every rotor hub down its rotor axis.

    Args:
        qpos (wp.array2d): Joint positions of each world, with the drones one after the other.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        start (wp.array2d): Start of each ray of each world in m, with the four rotors of a drone in a row.
        way (wp.array2d): Unit vector each ray follows.
    """
    world, ray = wp.tid()
    drone = ray / 4
    m = ray - drone * 4
    first = drone * nq
    attitude = wp.normalize(wp.quat(qpos[world, first + 4], qpos[world, first + 5], qpos[world, first + 6],
                                    qpos[world, first + 3]))
    start[world, ray] = wp.vec3(qpos[world, first], qpos[world, first + 1], qpos[world, first + 2]) \
        + wp.quat_rotate(attitude, hubs[m])
    way[world, ray] = wp.quat_rotate(attitude, wp.vec3(0.0, 0.0, -1.0))


class GroundRays:
    """Casts one ray per rotor at the geoms of group 0, which holds the floor and no part of a drone."""

    def __init__(self, model_wp, data, layout, rows, hubs):
        """
        Args:
            model_wp (mujoco_warp.Model): Model of the simulation.
            data (mujoco_warp.Data): Data of the simulation, whose qpos and geom places are read.
            layout (DroneLayout): Where each drone lies in the state.
            rows (int): Number of drones in all worlds together.
            hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        """
        device = data.qvel.device
        self._model, self._data = model_wp, data
        size = (rows // layout.drones, layout.drones * 4)
        self.start = wp.zeros(size, dtype=wp.vec3, device=device)
        self.way = wp.zeros(size, dtype=wp.vec3, device=device)
        # Distance from each rotor to what its ray hits in m, and minus one where it hits nothing
        self.distance = wp.full(size, -1.0, dtype=float, device=device)
        self.geom = wp.full(size, -1, dtype=wp.int32, device=device)
        self.normal = wp.zeros(size, dtype=wp.vec3, device=device)
        self._no_body = wp.full(size[1], -1, dtype=wp.int32, device=device)
        self._groups = vec6f(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._aim = wp.launch(aim_rays, dim=size, inputs=[data.qpos, hubs, layout.drones, layout.nq],
                              outputs=[self.start, self.way], device=device, record_cmd=True)

    def launch(self):
        """Aim and cast the rays of one physics step, which go into its CUDA graph."""
        self._aim.launch()
        mujoco_warp.rays(self._model, self._data, self.start, self.way, self._groups, True, self._no_body,
                         self.distance, self.geom, self.normal)
