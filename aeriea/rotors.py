"""Rotor model of the quadcopter for batches of drones."""
import numpy as np
import torch
import warp as wp

from .params import ROTOR_JOINTS


@wp.kernel
def write_controls(motors: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), running: wp.array(dtype=wp.int32),
                   drones: int, width: int, controls: int, dofs: wp.vec4i, spin: wp.vec4, omega_max: float,
                   k_thrust: float, ctrl: wp.array2d(dtype=float)):
    """
    Turn the motor outputs of every running drone into the controls of the model.

    Args:
        motors (wp.array2d): Output of the four motors of each drone and world between 0 and 1.
        qvel (wp.array2d): Joint velocities of each world, with the drones one after the other.
        running (wp.array): One for each drone and world that is running. The others keep their controls.
        drones (int): Drones in each world.
        width (int): Joint velocities of one drone.
        controls (int): Controls of one drone.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor, where plus one is counter-clockwise from above.
        omega_max (float): Top rotor speed in rad/s.
        k_thrust (float): Thrust in N per rad²/s².
        ctrl (wp.array2d): Four speed commands in rad/s and four thrusts in N for each drone, world after world.
    """
    i = wp.tid()
    if running[i] == 0:
        return
    world = i / drones
    drone = i - world * drones
    for m in range(4):
        omega = wp.max(spin[m] * qvel[world, drone * width + dofs[m]], 0.0)
        ctrl[world, drone * controls + m] = motors[i, m] * omega_max
        ctrl[world, drone * controls + 4 + m] = k_thrust * omega * omega


class Rotors:
    """
    Four rotors per drone whose thrust grows with speed squared.

    Every table has one row per drone and world, so the rotors of a drone sit where they sit in the single scene.
    """

    def __init__(self, model, device):
        """
        Args:
            model (mujoco.MjModel): Model whose first drone gives the places and the constants of them all.
            device (torch.device): Device the simulation runs on.
        """
        # Thrust in N per rad²/s² and top speed in rad/s from the model file
        self.k_thrust = float(model.numeric("rotor_k_thrust").data[0])
        self.omega_max = float(model.numeric("rotor_omega_max").data[0])
        dofs = [model.jnt_dofadr[model.joint(j).id] for j in ROTOR_JOINTS]
        self.dofs = torch.as_tensor(dofs, device=device, dtype=torch.long)
        # Spin direction of each rotor, where plus one is counter-clockwise from above
        self.spin = torch.as_tensor(np.sign(model.actuator_gear[:4, 0]), dtype=torch.float32, device=device)

    def control(self, motors, qvel):
        """
        Turn motor outputs into the controls of the model.

        Args:
            motors (torch.Tensor): Output of the four motors of each world between 0 and 1.
            qvel (torch.Tensor): Joint velocities of each world.
        Returns:
            ctrl (torch.Tensor): Four speed commands in rad/s and four thrusts in N for each world.
        """
        omega = torch.clamp(self.spin * qvel[:, self.dofs], min=0.0)
        return torch.cat([motors * self.omega_max, self.k_thrust * omega**2], dim=1)

    def spin_up(self, qvel, omega, mask=None):
        """
        Set the rotors of some worlds spinning.

        Args:
            qvel (torch.Tensor): Joint velocities of each world, changed in place.
            omega (float): Rotor speed in rad/s.
            mask (torch.Tensor, None): Whether the rotors of each world are set, or None for every world.
        """
        speed = self.spin * omega
        if mask is not None:
            speed = torch.where(mask.unsqueeze(1), speed, qvel[:, self.dofs])
        qvel[:, self.dofs] = speed
