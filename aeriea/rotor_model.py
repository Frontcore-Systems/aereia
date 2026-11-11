"""
The rotor model of the quadcopter.

Simple usage:

    rotors = RotorModel(model)
    while running:
        rotors.command(data, rotors.throttle_to_omega(throttle))   # or four speeds in rad/s
        rotors.apply(data)                                         # before EVERY mj_step
        mujoco.mj_step(model, data)

The model is the one of the UZH drone-racing papers:

    motor     d(omega)/dt = (omega_cmd - omega) / tau
    thrust    f   = k_thrust * omega^2       along the rotor axis, at the hub
    torque    tau = k_torque * omega^2       on the airframe, against the spin

and it is split between the MJCF and this file:

    in the MJCF   motor_N   a speed servo on the propeller hinge. The rotor
                            speed omega IS the hinge velocity, and the lag is
                            rigid-body dynamics: rotor inertia / servo gain = tau;
                  thrust_N  a force at the hub along the rotor axis, with the
                            reaction torque in its gear.
    here          the thrust law. MuJoCo has no force that is quadratic in a
                  joint velocity, so thrust_N.ctrl = k_thrust * omega^2 is
                  written from the hinge speeds before every step.


"""
from __future__ import annotations

import mujoco
import numpy as np

N_ROTORS = 4


def _numeric(model: mujoco.MjModel, name: str) -> float:
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name)
    if i < 0:
        raise ValueError(f"the model has no <numeric name={name!r}>: it was generated without the rotor model")
    return float(model.numeric_data[model.numeric_adr[i]])


class RotorModel:
    """
    The four rotors of a loaded model: constants, commands, the thrust law and
    the read-outs.

    """

    def __init__(self, model: mujoco.MjModel):
        self.k_thrust = _numeric(model, "rotor_k_thrust")
        self.k_torque = _numeric(model, "rotor_k_torque")
        self.tau = _numeric(model, "rotor_tau")
        self.omega_idle = _numeric(model, "rotor_omega_idle")
        self.omega_max = _numeric(model, "rotor_omega_max")
        self.inertia = _numeric(model, "rotor_inertia")

        A, J = mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_JOINT
        names = range(1, N_ROTORS + 1)
        self.motor_ids = np.array([mujoco.mj_name2id(model, A, f"motor_{n}") for n in names])
        self.thrust_ids = np.array([mujoco.mj_name2id(model, A, f"thrust_{n}") for n in names])
        joints = np.array([mujoco.mj_name2id(model, J, f"propeller_{n}_spin") for n in names])
        if min(self.motor_ids.min(), self.thrust_ids.min(), joints.min()) < 0:
            raise ValueError("the model lacks motor_N / thrust_N actuators or propeller_N_spin joints")
        self.dofs = model.jnt_dofadr[joints]
        # The spin direction of each rotor is the gear of its motor: +1
        # counter-clockwise seen from above, -1 clockwise.
        self.spin = np.sign(model.actuator_gear[self.motor_ids, 0])
        self.max_thrust = self.k_thrust * self.omega_max ** 2

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def throttle_to_omega(self, throttle, armed: bool = True) -> np.ndarray:
        """
        Rotor speed command for a throttle in [0, 1], one value or one per rotor.

        Disarmed is zero speed. Armed, the speed goes linearly from idle to the
        maximum, as a speed-controlled ESC does, so the thrust is quadratic in
        the throttle.

        """
        if not armed:
            return np.zeros(N_ROTORS)
        t = np.clip(np.broadcast_to(np.asarray(throttle, dtype=float), (N_ROTORS,)), 0.0, 1.0)
        return self.omega_idle + t * (self.omega_max - self.omega_idle)

    def command(self, data: mujoco.MjData, omega_cmd) -> None:
        """Set the commanded rotor speeds, in rad/s: one value or one per rotor."""
        cmd = np.broadcast_to(np.asarray(omega_cmd, dtype=float), (N_ROTORS,))
        data.ctrl[self.motor_ids] = np.clip(cmd, 0.0, self.omega_max)

    def apply(self, data: mujoco.MjData) -> None:
        """
        The thrust law: thrust = k_thrust * omega^2, from the hinge speeds as
        they are now. Call it before every mj_step.

        """
        data.ctrl[self.thrust_ids] = self.k_thrust * self.omega(data) ** 2

    # ------------------------------------------------------------------
    # Read-outs
    # ------------------------------------------------------------------

    def omega(self, data: mujoco.MjData) -> np.ndarray:
        """Rotor speeds in rad/s, positive in each rotor's own spin direction; never negative."""
        return np.maximum(self.spin * data.qvel[self.dofs], 0.0)

    def omega_command(self, data: mujoco.MjData) -> np.ndarray:
        return data.ctrl[self.motor_ids].copy()

    def thrust(self, data: mujoco.MjData) -> np.ndarray:
        """Thrust of each rotor in N, as applied in the last step."""
        return data.actuator_force[self.thrust_ids].copy()

    def hover_omega(self, weight: float) -> float:
        """Rotor speed, in rad/s, at which four equal rotors carry `weight` newtons."""
        return float(np.sqrt(weight / (N_ROTORS * self.k_thrust)))

    def hover_throttle(self, weight: float) -> float:
        return (self.hover_omega(weight) - self.omega_idle) / (self.omega_max - self.omega_idle)
