"""
Fly one quadcopter of aeriea from the floor through a few waypoints with the PD rate controller.

    python examples/fly_waypoints.py                 # On the first CUDA device, or the CPU without one
    python examples/fly_waypoints.py --aero          # With the rotor drag, the vortex ring state, and the ground effect

The controller flies to points and does not race.
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

import aeriea
from aeriea.plant_stepper import PlantStepper
from pd_rate_controller import PdRateController

MODEL = Path(aeriea.__file__).resolve().parent / "robots" / "frame_a" / "mjcf" / "scene.xml"

# Points to fly through in m, the first one straight above the start
WAYPOINTS = ((0.0, 0.0, 1.5), (2.0, 0.0, 1.5), (2.0, 2.0, 2.0), (0.0, 2.0, 1.5), (0.0, 0.0, 1.0))

# A point counts as reached this close to it in m and this slow in m/s
REACH, SETTLE = 0.15, 0.3

# Longest flight to one point in s
LEG_LIMIT = 8.0


def default_device():
    """
    Pick the device the physics runs on.

    Returns:
        device (str): The first CUDA device, or the CPU without one.
    """
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


def fly(waypoints=WAYPOINTS, device=None, aero=False):
    """
    Fly through every waypoint in order.

    Args:
        waypoints (tuple): Points in m.
        device (str, None): Warp device, or None for the default one.
        aero (bool): Whether the rotor drag, the vortex ring state, and the ground effect are on.
    Returns:
        times (list): Time in s at which each point was reached, or None for one that was not.
        position (np.ndarray): Place of the drone at the end in m.
    """
    flags = dict(flap=True, vrs=True, ground=True) if aero else {}
    stepper = PlantStepper(MODEL, 1, device=device or default_device(), graph=True, **flags)
    controller = PdRateController(mujoco.MjModel.from_xml_path(str(MODEL)))
    clock, times = 0.0, []
    qpos, qvel = stepper.data.qpos.numpy()[0], stepper.data.qvel.numpy()[0]
    for target in waypoints:
        reached, began = None, clock
        while clock - began < LEG_LIMIT:
            stepper.step(controller.motors(qpos, qvel, target)[None])
            clock += stepper.model.opt.timestep
            qpos, qvel = stepper.data.qpos.numpy()[0], stepper.data.qvel.numpy()[0]
            if not np.all(np.isfinite(qpos)):
                return times + [None] * (len(waypoints) - len(times)), qpos[0:3]
            if np.linalg.norm(qpos[0:3] - target) < REACH and np.linalg.norm(qvel[0:3]) < SETTLE:
                reached = clock
                break
        times.append(reached)
    return times, qpos[0:3].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="Warp device, the first CUDA device by default")
    parser.add_argument("--aero", action="store_true", help="turn on the rotor drag, the VRS, and the ground effect")
    args = parser.parse_args()
    start = time.perf_counter()
    times, position = fly(device=args.device, aero=args.aero)
    for target, reached in zip(WAYPOINTS, times):
        print(f"{target}: " + ("not reached" if reached is None else f"reached at {reached:.2f} s"))
    print(f"ends at {np.round(position, 3)} after {time.perf_counter() - start:.1f} s of wall time")


if __name__ == "__main__":
    main()
