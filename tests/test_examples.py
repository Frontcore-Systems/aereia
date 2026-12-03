"""The examples fly as their README says."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import fly_waypoints  # noqa: E402
from pd_rate_controller import PdRateController  # noqa: E402

# One world launches every kernel of a step one by one on the CPU, which takes minutes for these flights
needs_cuda = pytest.mark.skipif(wp.get_cuda_device_count() == 0, reason="a recorded step needs a CUDA device")


@needs_cuda
def test_the_pd_rate_controller_takes_off_and_reaches_every_waypoint():
    times, position = fly_waypoints.fly()
    assert None not in times, f"waypoints reached at {times}"
    assert np.linalg.norm(position - fly_waypoints.WAYPOINTS[-1]) < fly_waypoints.REACH


@needs_cuda
def test_the_hover_env_passes_the_gymnasium_checks_and_the_pd_rate_controller_holds_it():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from hover_env import MODEL, HoverEnv

    check_env(HoverEnv(max_steps=20), skip_render_check=True)
    env = HoverEnv(steps_per_action=1, max_steps=3000)
    controller = PdRateController(mujoco.MjModel.from_xml_path(str(MODEL)))
    obs, info = env.reset(seed=1)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(controller.motors(info["qpos"], info["qvel"], env.target))
        done = terminated or truncated
    assert not terminated and np.linalg.norm(obs[0:3]) < 0.05
