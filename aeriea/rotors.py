"""Rotor model of the quadcopter for batches of worlds."""
import numpy as np
import torch

from .params import ROTOR_JOINTS


class Rotors:
    """Four rotors per world, with a thrust that grows with speed squared."""

    def __init__(self, model, device):
        """
        Args:
            model (mujoco.MjModel): Model of the quadcopter.
            device (torch.device): Device the simulation runs on.
        """
        # Thrust in N per rad^2/s^2, and top speed in rad/s, from the model file.
        self.k_thrust = float(model.numeric("rotor_k_thrust").data[0])
        self.omega_max = float(model.numeric("rotor_omega_max").data[0])
        dofs = [model.jnt_dofadr[model.joint(j).id] for j in ROTOR_JOINTS]
        self.dofs = torch.as_tensor(dofs, device=device, dtype=torch.long)
        # Spin direction of each rotor, plus one for counter-clockwise seen from above.
        self.spin = torch.as_tensor(np.sign(model.actuator_gear[:4, 0]), dtype=torch.float32, device=device)

    def control(self, motors, qvel):
        """
        Turn motor outputs into the controls of the model.

        Args:
            motors (torch.Tensor): Output of the four motors of each world, from 0 to 1.
            qvel (torch.Tensor): Joint velocities of each world.
        Returns:
            ctrl (torch.Tensor): Four speed commands in rad/s, then four thrusts in N, for each world.
        """
        omega = torch.clamp(self.spin * qvel[:, self.dofs], min=0.0)
        return torch.cat([motors * self.omega_max, self.k_thrust * omega**2], dim=1)

    def spin_up(self, qvel, idx, omega):
        """
        Set the rotors of some worlds spinning.

        Args:
            qvel (torch.Tensor): Joint velocities of each world, changed in place.
            idx (torch.Tensor): Indices of the worlds.
            omega (float): Rotor speed in rad/s.
        """
        qvel[idx.unsqueeze(1), self.dofs.unsqueeze(0)] = self.spin * omega
