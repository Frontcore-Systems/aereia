"""Rotor model of the quadcopter for MuJoCo."""
from __future__ import annotations

import mujoco
import numpy as np

N_ROTORS = 4


def _numeric(model: mujoco.MjModel, name: str) -> float:
    """
    Read one constant from the model.

    Args:
        model (mujoco.MjModel): Model of the quadcopter.
        name (str): Name of the numeric element.
    Returns:
        value (float): Value of the constant.
    """
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name)
    if i < 0:
        raise ValueError(f"the model has no <numeric name={name!r}>: it was generated without the rotor model")
    return float(model.numeric_data[model.numeric_adr[i]])


class RotorModel:
    """Four rotors with a speed lag and a thrust that grows with speed squared."""

    def __init__(self, model: mujoco.MjModel, prefix: str = ""):
        """
        Args:
            model (mujoco.MjModel): Model of the quadcopter.
            prefix (str): What the names of this quadcopter start with in a scene of several.
        """
        self.k_thrust = _numeric(model, "rotor_k_thrust")
        self.k_torque = _numeric(model, "rotor_k_torque")
        self.tau = _numeric(model, "rotor_tau")
        self.omega_idle = _numeric(model, "rotor_omega_idle")
        self.omega_max = _numeric(model, "rotor_omega_max")
        self.inertia = _numeric(model, "rotor_inertia")

        A, J = mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_JOINT
        names = range(1, N_ROTORS + 1)
        # The constants above are shared, since every quadcopter of a scene is the same airframe
        self.prefix = prefix
        self.motor_ids = np.array([mujoco.mj_name2id(model, A, f"{prefix}motor_{n}") for n in names])
        self.thrust_ids = np.array([mujoco.mj_name2id(model, A, f"{prefix}thrust_{n}") for n in names])
        joints = np.array([mujoco.mj_name2id(model, J, f"{prefix}propeller_{n}_spin") for n in names])
        if min(self.motor_ids.min(), self.thrust_ids.min(), joints.min()) < 0:
            raise ValueError("the model lacks motor_N / thrust_N actuators or propeller_N_spin joints")
        self.dofs = model.jnt_dofadr[joints]
        # The motor gear holds the spin direction of each rotor
        self.spin = np.sign(model.actuator_gear[self.motor_ids, 0])
        self.max_thrust = self.k_thrust * self.omega_max ** 2

    def throttle_to_omega(self, throttle, armed: bool = True) -> np.ndarray:
        """
        Turn a throttle into rotor speeds.

        Args:
            throttle (float or array): Throttle between 0 and 1 for all rotors or each one.
            armed (bool): Whether the motors are armed.
        Returns:
            omega (np.ndarray): Speed command of each rotor in rad/s.
        """
        if not armed:
            return np.zeros(N_ROTORS)
        t = np.clip(np.broadcast_to(np.asarray(throttle, dtype=float), (N_ROTORS,)), 0.0, 1.0)
        return self.omega_idle + t * (self.omega_max - self.omega_idle)

    def command(self, data: mujoco.MjData, omega_cmd) -> None:
        """
        Set the speed command of the rotors.

        Args:
            data (mujoco.MjData): State of the simulation.
            omega_cmd (float or array): Speed command in rad/s for all rotors or each one.
        """
        cmd = np.broadcast_to(np.asarray(omega_cmd, dtype=float), (N_ROTORS,))
        data.ctrl[self.motor_ids] = np.clip(cmd, 0.0, self.omega_max)

    def apply(self, data: mujoco.MjData) -> None:
        """
        Set the thrust of each rotor from its speed. Call it before every physics step.

        Args:
            data (mujoco.MjData): State of the simulation.
        """
        data.ctrl[self.thrust_ids] = self.k_thrust * self.omega(data) ** 2

    def omega(self, data: mujoco.MjData) -> np.ndarray:
        """
        Read the speed of the rotors.

        Args:
            data (mujoco.MjData): State of the simulation.
        Returns:
            omega (np.ndarray): Speed of each rotor in rad/s, never negative.
        """
        return np.maximum(self.spin * data.qvel[self.dofs], 0.0)

    def omega_command(self, data: mujoco.MjData) -> np.ndarray:
        """
        Read the speed command of the rotors.

        Args:
            data (mujoco.MjData): State of the simulation.
        Returns:
            omega (np.ndarray): Speed command of each rotor in rad/s.
        """
        return data.ctrl[self.motor_ids].copy()

    def thrust(self, data: mujoco.MjData) -> np.ndarray:
        """
        Read the thrust applied in the last physics step.

        Args:
            data (mujoco.MjData): State of the simulation.
        Returns:
            thrust (np.ndarray): Thrust of each rotor in N.
        """
        return data.actuator_force[self.thrust_ids].copy()

    def warp(self, model: mujoco.MjModel, data_wp):
        """
        Make the same rotors for MuJoCo Warp.

        Args:
            model (mujoco.MjModel): Model of the quadcopter on the host.
            data_wp (mujoco_warp.Data): State of the simulation on the device.
        Returns:
            rotors (RotorModelWarp): Rotors that run on the device.
        """
        from .rotor_model_warp import RotorModelWarp
        return RotorModelWarp(model, data_wp, self.prefix)

    def hover_omega(self, weight: float) -> float:
        """
        Find the rotor speed that carries a weight.

        Args:
            weight (float): Weight of the vehicle in N.
        Returns:
            omega (float): Speed of each rotor in rad/s.
        """
        return float(np.sqrt(weight / (N_ROTORS * self.k_thrust)))

    def hover_throttle(self, weight: float) -> float:
        """
        Find the throttle that carries a weight.

        Args:
            weight (float): Weight of the vehicle in N.
        Returns:
            throttle (float): Throttle between 0 and 1.
        """
        return (self.hover_omega(weight) - self.omega_idle) / (self.omega_max - self.omega_idle)
