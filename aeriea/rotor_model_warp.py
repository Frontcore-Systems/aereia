"""Rotor model of the quadcopter for MuJoCo Warp."""
from __future__ import annotations

import mujoco
import numpy as np
import warp as wp

from .rotor_model import N_ROTORS, RotorModel


@wp.kernel
def _rotor_law(
    qvel: wp.array2d(dtype=float),
    omega_cmd: wp.array2d(dtype=float),
    dofs: wp.array(dtype=int),
    spin: wp.array(dtype=float),
    motor_ids: wp.array(dtype=int),
    thrust_ids: wp.array(dtype=int),
    k_thrust: float,
    omega_max: float,
    ctrl: wp.array2d(dtype=float),
):
    """Write the speed command and the thrust of one rotor in one world."""
    world, i = wp.tid()
    ctrl[world, motor_ids[i]] = wp.clamp(omega_cmd[world, i], 0.0, omega_max)
    omega = wp.max(spin[i] * qvel[world, dofs[i]], 0.0)
    ctrl[world, thrust_ids[i]] = k_thrust * omega * omega


class RotorModelWarp:
    """Four rotors in every world of a MuJoCo Warp simulation."""

    def __init__(self, mjm: mujoco.MjModel, d, prefix: str = ""):
        """
        Args:
            mjm (mujoco.MjModel): Model of the quadcopter on the host.
            d (mujoco_warp.Data): State of the simulation on the device.
            prefix (str): What the names of this quadcopter start with in a scene of several.
        """
        self.ref = RotorModel(mjm, prefix)
        self.d = d
        self.device = d.qvel.device
        self.nworld = d.qvel.shape[0]
        self.dofs = wp.array(self.ref.dofs, dtype=int, device=self.device)
        self.spin = wp.array(self.ref.spin, dtype=float, device=self.device)
        self.motor_ids = wp.array(self.ref.motor_ids, dtype=int, device=self.device)
        self.thrust_ids = wp.array(self.ref.thrust_ids, dtype=int, device=self.device)
        # The commands stay on the device so a recorded graph reads the latest ones.
        self.omega_cmd = wp.zeros((self.nworld, N_ROTORS), dtype=float, device=self.device)

    def command(self, omega_cmd) -> None:
        """
        Set the speed command of the rotors.

        Args:
            omega_cmd (float or array): Speed command in rad/s for all rotors, each rotor, or each world.
        """
        cmd = np.broadcast_to(np.asarray(omega_cmd, dtype=np.float32), (self.nworld, N_ROTORS))
        self.omega_cmd.assign(np.ascontiguousarray(cmd))

    def apply(self) -> None:
        """Set the thrust of each rotor from its speed. Call it before every physics step."""
        wp.launch(_rotor_law, dim=(self.nworld, N_ROTORS),
                  inputs=[self.d.qvel, self.omega_cmd, self.dofs, self.spin, self.motor_ids, self.thrust_ids,
                          self.ref.k_thrust, self.ref.omega_max],
                  outputs=[self.d.ctrl], device=self.device)

    def omega(self) -> np.ndarray:
        """
        Read the speed of the rotors.

        Returns:
            omega (np.ndarray): Speed of each rotor of each world in rad/s.
        """
        return np.maximum(self.ref.spin * self.d.qvel.numpy()[:, self.ref.dofs], 0.0)

    def thrust(self) -> np.ndarray:
        """
        Read the thrust applied in the last physics step.

        Returns:
            thrust (np.ndarray): Thrust of each rotor of each world in N.
        """
        return self.d.actuator_force.numpy()[:, self.ref.thrust_ids]
