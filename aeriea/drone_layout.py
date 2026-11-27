"""Where each drone of a scene lies in the state, the controls, and the bodies."""
import mujoco
import numpy as np

from .params import ACTUATORS, ROOT_BODY
from .scene_builder import drone_prefix


class DroneLayout:
    """
    Finds each drone's part of qpos, qvel, ctrl, and the bodies from the names of the model.

    The drones lie one after the other with the same size, so a table of worlds turns into one row per drone and
    world without a copy. Inside a row the root pose and velocity sit where they sit in the single scene.
    """

    # Place of the root position, quaternion, velocity, and body rates inside the row of one drone
    pos, quat = slice(0, 3), slice(3, 7)
    lin_vel, ang_vel = slice(0, 3), slice(3, 6)
    # Root pose and root velocity as one piece each
    pose, twist = slice(0, 7), slice(0, 6)

    def __init__(self, model, drones=1):
        """
        Args:
            model (mujoco.MjModel): Model with the drones of scene_builder.
            drones (int): Number of drones in the model.
        """
        self.drones = int(drones)
        self.prefixes = [drone_prefix(drone) for drone in range(self.drones)]
        self.roots, self.qpos_adr, self.dof_adr, self.ctrl_adr, bodies, geoms = [], [], [], [], [], []
        for prefix in self.prefixes:
            root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + ROOT_BODY)
            if root < 0:
                raise ValueError(f"the model has no body named {prefix + ROOT_BODY!r}: was it built for "
                                 f"{self.drones} drones?")
            joint = model.body_jntadr[root]
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"the body {prefix + ROOT_BODY!r} needs a free joint")
            self.roots.append(int(root))
            self.qpos_adr.append(int(model.jnt_qposadr[joint]))
            self.dof_adr.append(int(model.jnt_dofadr[joint]))
            self.ctrl_adr.append(int(model.actuator(prefix + ACTUATORS[0]).id))
            bodies.append(np.flatnonzero(model.body_rootid == root))
            geoms.append(np.flatnonzero(model.body_rootid[model.geom_bodyid] == root))
        # Bodies and geoms of each drone, one row per drone
        self.bodies, self.geoms = np.stack(bodies), np.stack(geoms)
        self.nq, self.nv, self.nu = (self._width(adr, total) for adr, total in (
            (self.qpos_adr, model.nq), (self.dof_adr, model.nv), (self.ctrl_adr, model.nu)))

    def _width(self, addresses, total):
        """
        Check that the drones lie one after the other with the same size and fill the whole table.

        Args:
            addresses (list): First entry of each drone.
            total (int): Entries of the whole model.
        Returns:
            width (int): Entries of one drone.
        """
        width = total // self.drones
        if total % self.drones or addresses != [drone * width for drone in range(self.drones)]:
            raise ValueError("the drones must lie one after the other in the model, with nothing else that moves")
        return width

    @staticmethod
    def prefix(drone):
        """
        Name what every part of one drone starts with in the scene.

        Args:
            drone (int): Number of the drone from 0.
        Returns:
            prefix (str): Nothing for drone 0 and like drone_1/ after.
        """
        return drone_prefix(drone)

    def name(self, drone, name):
        """
        Name a part of one drone as the model knows it.

        Args:
            drone (int): Number of the drone from 0.
            name (str): Name of the part in the single scene.
        Returns:
            name (str): Name of the part in this scene.
        """
        return self.prefixes[drone] + name

    def qpos(self, drone):
        """
        Find the joint positions of one drone.

        Args:
            drone (int): Number of the drone from 0.
        Returns:
            place (slice): Its entries of qpos.
        """
        return slice(self.qpos_adr[drone], self.qpos_adr[drone] + self.nq)

    def qvel(self, drone):
        """
        Find the joint velocities of one drone.

        Args:
            drone (int): Number of the drone from 0.
        Returns:
            place (slice): Its entries of qvel.
        """
        return slice(self.dof_adr[drone], self.dof_adr[drone] + self.nv)

    def ctrl(self, drone):
        """
        Find the controls of one drone.

        Args:
            drone (int): Number of the drone from 0.
        Returns:
            place (slice): Its entries of ctrl.
        """
        return slice(self.ctrl_adr[drone], self.ctrl_adr[drone] + self.nu)

    def rows(self, table):
        """
        Turn a table with one line per world into one line per drone and world, world after world.

        Args:
            table (torch.Tensor): qpos, qvel, or ctrl of every world, or anything else with the drones side by side.
        Returns:
            rows (torch.Tensor): The same memory with the drones of a world on lines that follow each other. With
                one drone it is the table itself.
        """
        if self.drones == 1:
            return table
        return table.view(table.shape[0] * self.drones, table.shape[1] // self.drones, *table.shape[2:])

    @staticmethod
    def side_by_side(drones, spacing):
        """
        Line the drones up beside drone 0, which keeps its place.

        Args:
            drones (int): Number of drones.
            spacing (float): Distance between two neighbours in m.
        Returns:
            aside (np.ndarray): How far each drone stands to the left of drone 0 in m, by turns right and left.
        """
        steps = [(drone + 1) // 2 * (-1 if drone % 2 else 1) for drone in range(drones)]
        return spacing * np.asarray(steps, dtype=np.float64)

    @staticmethod
    def parking(drones, spot, spacing):
        """
        Line the drones up where they are out of the way, like after a crash.

        Args:
            drones (int): Number of drones.
            spot (tuple): Place of drone 0 in m.
            spacing (float): Distance between two neighbours in m.
        Returns:
            places (np.ndarray): Place of each drone in m.
        """
        places = np.tile(np.asarray(spot, dtype=np.float64), (drones, 1))
        places[:, 1] += DroneLayout.side_by_side(drones, spacing)
        return places
