"""
Hold one quadcopter of aeriea at a point from four motor commands, with the Gymnasium API.

    python examples/hover_env.py         # Check the API, then let the PD rate controller fly it
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
import warp as wp

import aeriea
from aeriea.plant_stepper import PlantStepper

MODEL = Path(aeriea.__file__).resolve().parent / "robots" / "frame_a" / "mjcf" / "scene.xml"

# Rotor speed at which the drone starts, near its hover, in rad/s
START_SPEED = 970.0


class HoverEnv(gym.Env):
    """Rewards one drone for staying at a point, where an action is the command of its four motors."""

    metadata = {"render_modes": []}

    def __init__(self, target=(0.0, 0.0, 1.5), steps_per_action=10, max_steps=500, start_spread=0.5, device=None,
                 **aero):
        """
        Args:
            target (tuple): Point to hold in m.
            steps_per_action (int): Physics steps of 1 ms that one action is held for.
            max_steps (int): Actions after which an episode is cut short.
            start_spread (float): Half-width of the box around the target that a start is drawn from in m.
            device (str, None): Warp device, or None for the first CUDA device and else the CPU.
            **aero (bool): Flags of the rotor aerodynamics, which are flap, wake, vrs, and ground.
        """
        if steps_per_action < 1 or max_steps < 1:
            raise ValueError("steps_per_action and max_steps need to be at least 1")
        device = device or ("cuda:0" if wp.get_cuda_device_count() > 0 else "cpu")
        self.stepper = PlantStepper(MODEL, 1, device=device, graph=True, **aero)
        self.target = np.asarray(target, dtype=float)
        self.steps_per_action, self.max_steps, self.start_spread = steps_per_action, max_steps, start_spread
        self.start = self.stepper.state()
        self.dofs = self.stepper.rotors.dofs.cpu().numpy()
        self.spin = self.stepper.rotors.spin.cpu().numpy()
        self.action_space = gym.spaces.Box(0.0, 1.0, (4,), np.float32)
        # Position error in m, velocity in m/s, the rotation matrix, and the body rates in rad/s
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)
        self.steps = 0

    def _state(self):
        """
        Read the free joint of the drone.

        Returns:
            qpos (np.ndarray): Joint positions.
            qvel (np.ndarray): Joint velocities.
        """
        return self.stepper.data.qpos.numpy()[0].copy(), self.stepper.data.qvel.numpy()[0].copy()

    def _observe(self, qpos, qvel):
        """
        Build the observation from the state.

        Args:
            qpos (np.ndarray): Joint positions.
            qvel (np.ndarray): Joint velocities.
        Returns:
            obs (np.ndarray): Observation of observation_space.
        """
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, qpos[3:7] / max(np.linalg.norm(qpos[3:7]), 1e-9))
        return np.concatenate([qpos[0:3] - self.target, qvel[0:3], rotation, qvel[3:6]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        """
        Start the drone level near the target with its rotors near hover speed.

        Args:
            seed (int, None): Seed of the starts.
            options (dict, None): Not used.
        Returns:
            obs (np.ndarray): First observation.
            info (dict): The joint positions and velocities.
        """
        super().reset(seed=seed)
        state = {name: value.copy() for name, value in self.start.items()}
        qpos, qvel = state["qpos"][0], state["qvel"][0]
        qpos[0:3] = self.target + self.np_random.uniform(-self.start_spread, self.start_spread, 3)
        heading = self.np_random.uniform(-np.pi, np.pi)
        qpos[3:7] = (np.cos(heading / 2.0), 0.0, 0.0, np.sin(heading / 2.0))
        qvel[:] = 0.0
        qvel[self.dofs] = self.spin * START_SPEED
        self.stepper.set_state(state)
        if self.stepper.aero is not None:
            self.stepper.aero.restart(torch.ones(1, dtype=torch.bool, device=wp.device_to_torch(self.stepper.device)))
        self.steps = 0
        qpos, qvel = self._state()
        return self._observe(qpos, qvel), dict(qpos=qpos, qvel=qvel)

    def step(self, action):
        """
        Hold the motor commands for steps_per_action physics steps.

        Args:
            action (np.ndarray): Command of the four motors between 0 and 1.
        Returns:
            obs (np.ndarray): Observation after the action.
            reward (float): One for staying aloft, less the distance in m and a little of the speeds.
            terminated (bool): Whether the drone fell, flipped, flew off, or left finite numbers.
            truncated (bool): Whether the episode reached max_steps.
            info (dict): The joint positions and velocities.
        """
        motors = np.clip(np.asarray(action, dtype=np.float32).reshape(1, 4), 0.0, 1.0)
        for _ in range(self.steps_per_action):
            self.stepper.step(motors)
        self.steps += 1
        qpos, qvel = self._state()
        obs = self._observe(qpos, qvel)
        if not np.all(np.isfinite(obs)):
            return np.zeros_like(obs), -10.0, True, False, dict(qpos=qpos, qvel=qvel)
        distance = float(np.linalg.norm(obs[0:3]))
        reward = 1.0 - distance - 0.1 * float(np.linalg.norm(obs[3:6])) - 0.05 * float(np.linalg.norm(obs[15:18]))
        # Upside down is a body z axis that points below the horizon
        terminated = bool(qpos[2] < 0.05 or distance > 3.0 or obs[14] < 0.0)
        truncated = self.steps >= self.max_steps
        return obs, reward, terminated, truncated, dict(qpos=qpos, qvel=qvel)


def main():
    from gymnasium.utils.env_checker import check_env

    from pd_rate_controller import PdRateController

    check_env(HoverEnv(max_steps=20), skip_render_check=True)
    print("HoverEnv passes the Gymnasium checks")
    env = HoverEnv(steps_per_action=1, max_steps=4000)
    controller = PdRateController(mujoco.MjModel.from_xml_path(str(MODEL)))
    obs, info = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        action = controller.motors(info["qpos"], info["qvel"], env.target)
        obs, reward, terminated, truncated, info = env.step(action)
        total, done = total + reward, terminated or truncated
    print(f"the PD rate controller holds the drone {np.linalg.norm(obs[0:3]):.3f} m from the target after "
          f"{env.steps} ms, with a return of {total:.0f}")


if __name__ == "__main__":
    main()
