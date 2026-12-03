"""Every copy of the rotor law gives the controls of the reference kernel, to float32 rounding."""
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import aeriea
from aeriea.rotor_model import RotorModel
from aeriea.rotor_model_warp import RotorModelWarp
from aeriea.rotors import Rotors, write_controls

MODEL = Path(aeriea.__file__).resolve().parent / "robots" / "frame_a" / "mjcf" / "scene.xml"

# Largest gap to the reference as a share of the control, a few float32 roundings
RTOL = 1e-6


def inputs(model, rotors, rows=64):
    """
    Draw motor outputs and rotor speeds inside the range a flight controller gives.

    Args:
        model (mujoco.MjModel): Model of the quadcopter.
        rotors (Rotors): Rotor constants and the places of the rotor speeds.
        rows (int): Number of drones.
    Returns:
        motors (np.ndarray): Output of the four motors of each drone between 0 and 1.
        qvel (np.ndarray): Joint velocities of each drone, with the rotors turning forwards.
    """
    drawn = np.random.default_rng(3)
    motors = drawn.uniform(0.0, 1.0, (rows, 4)).astype(np.float32)
    motors[0], motors[1] = 0.0, 1.0
    omega = drawn.uniform(0.0, rotors.omega_max, (rows, 4)).astype(np.float32)
    qvel = np.zeros((rows, model.nv), np.float32)
    qvel[:, rotors.dofs.numpy()] = rotors.spin.numpy() * omega
    return motors, qvel


def reference(model, rotors, motors, qvel):
    """
    Run the rotor law kernel the plant runs.

    Args:
        model (mujoco.MjModel): Model of the quadcopter.
        rotors (Rotors): Rotor constants and the places of the rotor speeds.
        motors (np.ndarray): Output of the four motors of each drone between 0 and 1.
        qvel (np.ndarray): Joint velocities of each drone.
    Returns:
        ctrl (np.ndarray): Speed commands in rad/s and thrusts in N of each drone.
    """
    rows = len(motors)
    with wp.ScopedDevice("cpu"):
        ctrl = wp.zeros((rows, model.nu), dtype=float)
        wp.launch(write_controls, dim=rows,
                  inputs=[wp.array(motors, dtype=float), wp.array(qvel, dtype=float), wp.ones(rows, dtype=wp.int32),
                          1, model.nv, model.nu, wp.vec4i(*rotors.dofs.tolist()), wp.vec4(*rotors.spin.tolist()),
                          rotors.omega_max, rotors.k_thrust],
                  outputs=[ctrl])
        return ctrl.numpy()


def test_the_torch_copy_and_both_copies_of_the_viewer_give_the_controls_of_the_kernel():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    rotors = Rotors(model, torch.device("cpu"))
    motors, qvel = inputs(model, rotors)
    want = reference(model, rotors, motors, qvel)

    torch_copy = rotors.control(torch.from_numpy(motors), torch.from_numpy(qvel)).numpy()

    host = RotorModel(model)
    data = mujoco.MjData(model)
    host_copy = []
    for row in range(len(motors)):
        data.qvel[:] = qvel[row]
        host.command(data, motors[row] * host.omega_max)
        host.apply(data)
        host_copy.append(data.ctrl.copy())

    with wp.ScopedDevice("cpu"):
        data_wp = mjw.make_data(model, nworld=len(motors))
        data_wp.qvel.assign(qvel)
        device = RotorModelWarp(model, data_wp)
        device.command(motors * host.omega_max)
        device.apply()
        device_copy = data_wp.ctrl.numpy()

    for name, got in (("torch", torch_copy), ("host", np.asarray(host_copy)), ("warp", device_copy)):
        assert np.allclose(got, want, rtol=RTOL, atol=0.0), f"the {name} copy leaves the reference"
