"""A PD rate controller that flies one quadcopter to a point. It knows nothing of gates and does not race."""
import mujoco
import numpy as np

from aeriea.params import ROOT_BODY, ROTOR_SITES, THRUST_ACTUATORS


class PdRateController:
    """Turns the state of one drone and a target point into four motor commands."""

    def __init__(self, model, position_gain=1.5, velocity_gain=2.2, attitude_gain=7.0, rate_gain=18.0,
                 rate_damping=0.02, yaw_gain=2.0, yaw_rate_gain=3.0, max_tilt=0.5):
        """
        Args:
            model (mujoco.MjModel): Model with one quadcopter.
            position_gain (float): Acceleration per metre of position error in 1/s².
            velocity_gain (float): Acceleration per m/s of velocity in 1/s.
            attitude_gain (float): Body rate per radian of attitude error in 1/s.
            rate_gain (float): Angular acceleration per rad/s of body rate error in 1/s.
            rate_damping (float): Time constant of the damping on the measured roll and pitch acceleration in s.
            yaw_gain (float): Yaw rate per radian of heading error in 1/s.
            yaw_rate_gain (float): Yaw acceleration per rad/s of yaw rate error in 1/s.
            max_tilt (float): Largest tilt the position loop asks for in rad.
        """
        # Yaw has gains of its own, since the rotors turn the frame about z far more weakly than about x and y
        self.gains = dict(position=position_gain, velocity=velocity_gain, attitude=attitude_gain, rate=rate_gain,
                          damping=rate_damping, yaw=yaw_gain, yaw_rate=yaw_rate_gain)
        self.max_tilt = max_tilt
        self.dt = float(model.opt.timestep)
        self.gravity = float(abs(model.opt.gravity[2]))
        root = model.body(ROOT_BODY).id
        self.mass = float(model.body_subtreemass[root])
        self.k_thrust = float(model.numeric("rotor_k_thrust").data[0])
        self.omega_max = float(model.numeric("rotor_omega_max").data[0])
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        # Rotational inertia of the whole drone about its centre of mass in its own frame, in kg m²
        full = np.zeros((model.nv, model.nv))
        # MuJoCo 4 reads the mass matrix from the data, and earlier versions take its sparse form qM
        if hasattr(data, "qM"):
            mujoco.mj_fullM(model, full, data.qM)
        else:
            mujoco.mj_fullM(model, data, full)
        self.inertia = full[3:6, 3:6].copy()
        # Place of each rotor hub from the centre of mass in m, with the drone level as qpos0 holds it
        arms = np.array([data.site(name).xpos - data.subtree_com[root] for name in ROTOR_SITES])
        # Yaw moment of each rotor per newton of its thrust in m
        yaw = np.array([model.actuator(name).gear[5] for name in THRUST_ACTUATORS])
        # Thrust, roll, pitch, and yaw moment from the four rotor thrusts, and back
        allocation = np.stack([np.ones(4), arms[:, 1], -arms[:, 0], yaw])
        self.mix = np.linalg.inv(allocation)
        self.last_rates = np.zeros(3)

    def reset(self):
        """Forget the body rates of the last call, like after a new start."""
        self.last_rates = np.zeros(3)

    def motors(self, qpos, qvel, target, yaw=0.0):
        """
        Work out the motor commands of one control step.

        Args:
            qpos (np.ndarray): Joint positions of the drone, whose free joint comes first.
            qvel (np.ndarray): Joint velocities of the drone, whose free joint comes first.
            target (np.ndarray): Point to fly to in m.
            yaw (float): Heading to hold in rad.
        Returns:
            motors (np.ndarray): Command of the four motors between 0 and 1.
        """
        position, quat = np.asarray(qpos[0:3], float), np.asarray(qpos[3:7], float)
        velocity, rates = np.asarray(qvel[0:3], float), np.asarray(qvel[3:6], float)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, quat / max(np.linalg.norm(quat), 1e-9))
        rotation = rotation.reshape(3, 3)

        accel = self.gains["position"] * (np.asarray(target, float) - position) - self.gains["velocity"] * velocity
        # The tilt stays below max_tilt, and the drone never asks to fall faster than gravity
        lateral = np.linalg.norm(accel[:2])
        cap = self.gravity * np.tan(self.max_tilt)
        if lateral > cap:
            accel[:2] *= cap / lateral
        accel[2] = np.clip(accel[2], -0.8 * self.gravity, self.gravity)
        force = self.mass * (accel + np.array([0.0, 0.0, self.gravity]))
        thrust = max(float(force @ rotation[:, 2]), 0.0)

        # Attitude error as the turn from the body z axis to the wanted one, in the body frame
        tilt_error = rotation.T @ np.cross(rotation[:, 2], force / max(np.linalg.norm(force), 1e-9))
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        yaw_error = (yaw - heading + np.pi) % (2.0 * np.pi) - np.pi
        wanted = np.array([self.gains["attitude"] * tilt_error[0], self.gains["attitude"] * tilt_error[1],
                           self.gains["yaw"] * yaw_error])

        # PD on the body rates, with the damping on the measured rates only
        change = (rates - self.last_rates) / self.dt
        self.last_rates = rates
        # The damping leaves out yaw, since a motor that speeds up turns the frame through its reaction at once
        gain = np.array([self.gains["rate"], self.gains["rate"], self.gains["yaw_rate"]])
        damping = self.gains["damping"] * np.array([1.0, 1.0, 0.0])
        angular = gain * (wanted - rates) - gain * damping * change
        moment = self.inertia @ angular + np.cross(rates, self.inertia @ rates)

        forces = self.mix @ np.concatenate([[thrust], moment])
        forces = np.clip(forces, 0.0, self.k_thrust * self.omega_max ** 2)
        return (np.sqrt(forces / self.k_thrust) / self.omega_max).astype(np.float32)
