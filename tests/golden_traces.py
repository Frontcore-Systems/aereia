"""
Golden traces of the physics, which test_golden.py compares bit for bit.

Run this file to record them again, only after a named physics change.
"""
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "inference"))
from env import QuadHover  # noqa: E402
from env.params import AERO_FLAGS  # noqa: E402
from env.rotors import Rotors  # noqa: E402
from env.warp_control import write_controls  # noqa: E402
from plant_stepper import STATE_FIELDS, PlantStepper  # noqa: E402
from viewer.rotor_model import RotorModel  # noqa: E402
from viewer.rotor_model_warp import RotorModelWarp  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
META = FIXTURES / "golden_meta.json"

# Model in git that every trace flies, a copy of robots/frame_a/mjcf
MODEL = ROOT / "inference" / "mjcf" / "scene.xml"

# Every combination of the rotor aerodynamics flags, from none to all four
FLAGS = tuple(name.removeprefix("aero_") for name in AERO_FLAGS)
COMBOS = tuple(dict(zip(FLAGS, bits)) for bits in itertools.product((False, True), repeat=len(FLAGS)))

# Rotor speed near the hover in rad/s
HOVER_SPEED = 970.0

# Start of each drone of each world, as place in m, attitude w x y z, velocity in m/s, rates in rad/s, rotor speed
# in rad/s, and wind of the world in m/s
STARTS = (
    # Two level drones, one 0.5 m above the other, so the lower one sits in the wake
    (((0.0, 0.0, 1.0), (1, 0, 0, 0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), HOVER_SPEED),
     ((0.0, 0.0, 1.5), (1, 0, 0, 0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), HOVER_SPEED), (0.0, 0.0, 0.0)),
    # Forward flight at 10 m/s, pitched and turning, the second drone 1 m behind and 0.3 m above
    (((0.0, 0.0, 2.0), (0.96, 0.05, 0.27, 0.02), (10.0, 0.5, -0.3), (0.4, -0.6, 1.2), 1250.0),
     ((-1.0, 0.0, 2.3), (0.97, -0.03, 0.24, 0.0), (9.5, 0.0, 0.0), (-0.2, 0.3, 0.0), 1200.0), (0.0, 0.0, 0.0)),
    # Descent at 4 m/s through the vortex ring with a little forward speed, the drones 3 m apart
    (((0.0, 0.0, 3.0), (1, 0, 0, 0), (1.0, 0.0, -4.0), (0.0, 0.0, 0.0), HOVER_SPEED),
     ((3.0, 0.0, 3.0), (0.99, 0.1, 0.0, 0.0), (0.0, 0.5, -2.0), (0.0, 0.0, 0.5), 900.0), (0.0, 0.0, 0.0)),
    # Near the floor, one level and one tilted, moving over it
    (((0.0, 0.0, 0.08), (1, 0, 0, 0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), HOVER_SPEED),
     ((1.0, 0.0, 0.15), (0.98, 0.17, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1000.0), (1.0, 0.0, 0.0)),
    # Steady wind, with rotors near standstill and one turning backwards
    (((0.0, 0.0, 1.0), (1, 0, 0, 0), (2.0, -1.0, 0.5), (0.0, 0.0, 0.0), 0.5),
     ((0.0, 1.0, 1.0), (1, 0, 0, 0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -50.0), (2.0, -1.0, 0.5)),
    # Upside down and climbing fast, where the ground rays hit nothing
    (((0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 8.0), (2.0, 0.0, 0.0), 1500.0),
     ((0.0, 2.0, 1.0), (0.71, 0.0, 0.71, 0.0), (5.0, 5.0, 5.0), (0.0, 3.0, 0.0), 1400.0), (0.0, 0.0, 0.0)),
)

# Row of a drone that is not running, so it keeps its controls
STOPPED_ROW = 11

# Launches of the rotor aerodynamics on one state, long enough for three wake emissions
AERO_LAUNCHES = 25

# Physics steps of the physics alone and how often its state is kept
PLANT_STEPS, PLANT_EVERY = 300, 10

# Worlds and policy steps of the hover rollouts, and the step after which every other world restarts
HOVER_WORLDS, HOVER_STEPS, HOVER_RESTART = 8, 30, 15

# Settings of QuadHover each hover rollout flies
ALL_AERO = {f"aero_{flag}": True for flag in FLAGS}
HOVER_VARIANTS = dict(
    numpy=dict(fc_backend="numpy", domain_randomization=True),
    warp=dict(fc_backend="warp", domain_randomization=True),
    warp_aero=dict(fc_backend="warp", domain_randomization=True, **ALL_AERO),
    # Ten physics steps back to back, the order a CUDA graph of graph_steps records
    warp_aero_steps=dict(fc_backend="warp", domain_randomization=True, graph_steps=10, **ALL_AERO),
    # The step and the restart worked out on the device, the code a torch CUDA graph records
    warp_aero_torch_graph=dict(fc_backend="warp", domain_randomization=True, torch_graph=True, **ALL_AERO),
    # Without randomization, so the physics alone can fly its motor commands again
    warp_aero_plain=dict(fc_backend="warp", **ALL_AERO),
)
REPLAYED = "warp_aero_plain"

# Traces each device records, since MuJoCo Warp steps on a CUDA device do not repeat bit for bit
TRACES = dict(cpu=("rotor_aero", "plant_rollout", "hover_rollout"), cuda=("rotor_aero",))


def fingerprint(model):
    """
    Hash every number of a model, leaving out names and file paths.

    Args:
        model (mujoco.MjModel): Model to hash.
    Returns:
        digest (str): Hex digest of the arrays and the options.
    """
    digest = hashlib.sha256()
    for owner, prefix in ((model, ""), (model.opt, "opt.")):
        for name in sorted(dir(owner)):
            if name.startswith("_") or "name" in name or "path" in name or name == "nbuffer":
                continue
            value = getattr(owner, name)
            if isinstance(value, (np.ndarray, int, float)) and not isinstance(value, bool):
                digest.update((prefix + name).encode())
                digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def combo_name(flags):
    """
    Name a combination of the aerodynamics flags.

    Args:
        flags (dict): Whether each term is on, by its name in FLAGS.
    Returns:
        name (str): Names of the terms that are on joined by a plus, or none.
    """
    return "+".join(name for name in FLAGS if flags[name]) or "none"


def rotor_law():
    """
    Run every copy of the rotor law on the same motor outputs and rotor speeds.

    Returns:
        trace (dict): Controls of each copy, with the inputs they were given.
    """
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    rows = 16
    drawn = np.random.default_rng(7)
    # A few outputs beyond 0 and 1 and a few rotors turning backwards show where the copies clamp
    motors = drawn.uniform(-0.05, 1.05, (rows, 4)).astype(np.float32)
    motors[0], motors[1] = 0.0, 1.0
    rotors = Rotors(model, torch.device("cpu"))
    omega = drawn.uniform(-200.0, 1.05 * rotors.omega_max, (rows, 4)).astype(np.float32)
    qvel = np.zeros((rows, model.nv), np.float32)
    qvel[:, rotors.dofs.numpy()] = rotors.spin.numpy() * omega
    trace = dict(motors=motors, qvel=qvel)

    trace["sim_torch"] = rotors.control(torch.from_numpy(motors), torch.from_numpy(qvel)).numpy()

    with wp.ScopedDevice("cpu"):
        ctrl = wp.zeros((rows, model.nu), dtype=float)
        wp.launch(write_controls, dim=rows,
                  inputs=[wp.array(motors, dtype=float), wp.array(qvel, dtype=float), wp.ones(rows, dtype=wp.int32),
                          1, model.nv, model.nu, wp.vec4i(*rotors.dofs.tolist()), wp.vec4(*rotors.spin.tolist()),
                          rotors.omega_max, rotors.k_thrust],
                  outputs=[ctrl])
        trace["sim_warp"] = ctrl.numpy()

    viewer = RotorModel(model)
    data = mujoco.MjData(model)
    cpu = []
    for row in range(rows):
        data.qvel[:] = qvel[row]
        viewer.command(data, motors[row] * viewer.omega_max)
        viewer.apply(data)
        cpu.append(data.ctrl.copy())
    trace["viewer_cpu"] = np.asarray(cpu)

    with wp.ScopedDevice("cpu"):
        data_wp = mjw.make_data(model, nworld=rows)
        data_wp.qvel.assign(qvel)
        rotors_wp = RotorModelWarp(model, data_wp)
        rotors_wp.command(motors * viewer.omega_max)
        rotors_wp.apply()
        trace["viewer_warp"] = data_wp.ctrl.numpy()
    return trace


def place(stepper, starts):
    """
    Put every drone of every world at its start of STARTS.

    Args:
        stepper (PlantStepper): Physics to write the starts into.
        starts (tuple): One start of STARTS per world.
    """
    state = stepper.state()
    nq, nv = stepper.layout.nq, stepper.layout.nv
    qpos = state["qpos"].reshape(stepper.rows, nq)
    qvel = state["qvel"].reshape(stepper.rows, nv)
    qpos[:] = stepper.model.qpos0[:nq]
    qvel[:] = 0.0
    dofs, spin = stepper.rotors.dofs.cpu().numpy(), stepper.rotors.spin.cpu().numpy()
    for world, start in enumerate(starts):
        for drone in range(stepper.drones):
            pos, quat, velocity, rates, speed = start[drone]
            row = world * stepper.drones + drone
            qpos[row, 0:3], qpos[row, 3:7] = pos, np.asarray(quat) / np.linalg.norm(quat)
            qvel[row, 0:3], qvel[row, 3:6] = velocity, rates
            qvel[row, dofs] = spin * speed
    stepper.model_wp.opt.wind.assign(np.asarray([start[-1] for start in starts], np.float32))
    stepper.set_state(dict(qpos=state["qpos"], qvel=state["qvel"]))


def scale_coefficients(aero, drawn):
    """
    Give every drone its own coefficients, with a wake turbulence that is not zero.

    Args:
        aero (RotorAero): Rotor aerodynamics whose coefficient table is written.
        drawn (np.random.Generator): Source of the factors.
    """
    table = np.tile(np.asarray(aero.nominal, np.float32), (aero.coefficients.shape[0], 1))
    table *= drawn.uniform(0.5, 1.5, table.shape).astype(np.float32)
    table[:, 4] = 0.05 * drawn.uniform(0.5, 1.5, table.shape[0])
    aero.coefficients.assign(table)


def rotor_aero(device):
    """
    Launch the rotor law and the rotor aerodynamics again and again on fixed states, for every combination of flags.

    Args:
        device (str): Warp device to run on.
    Returns:
        trace (dict): Controls, applied forces and moments, wake wind, and thrust noise after each launch.
    """
    trace = {}
    for flags in COMBOS:
        for coefficients in ("nominal", "scaled"):
            if coefficients == "scaled" and not any(flags.values()):
                continue
            stepper = PlantStepper(MODEL, len(STARTS), drones=2, device=device, **flags)
            place(stepper, STARTS)
            running = np.ones(stepper.rows, np.int32)
            running[STOPPED_ROW] = 0
            stepper.running.assign(running)
            drawn = np.random.default_rng(11)
            if coefficients == "scaled":
                scale_coefficients(stepper.aero, drawn)
            motors = drawn.uniform(0.2, 0.8, (stepper.rows, 4)).astype(np.float32)
            kept = {name: [] for name in ("ctrl", "qfrc_applied", "local_wind", "noise")}
            for _ in range(AERO_LAUNCHES):
                stepper.controls(motors)
                kept["ctrl"].append(stepper.data.ctrl.numpy().copy())
                kept["qfrc_applied"].append(stepper.data.qfrc_applied.numpy().copy())
                if stepper.aero is not None:
                    kept["local_wind"].append(stepper.aero.local_wind.numpy().copy())
                    if hasattr(stepper.aero, "noise"):
                        kept["noise"].append(stepper.aero.noise.numpy().copy())
            prefix = f"{combo_name(flags)}/{coefficients}/"
            trace.update({prefix + name: np.asarray(values) for name, values in kept.items() if values})
    return trace


def plant_rollout(device):
    """
    Fly two drones per world on the physics alone with seeded motor commands, for every combination of flags.

    Args:
        device (str): Warp device to run on.
    Returns:
        trace (dict): State, controls, applied forces, and wake wind every PLANT_EVERY physics steps.
    """
    trace = {}
    starts = STARTS[:4]
    for flags in COMBOS:
        stepper = PlantStepper(MODEL, len(starts), drones=2, device=device, **flags)
        place(stepper, starts)
        drawn = np.random.default_rng(13)
        hover = HOVER_SPEED / stepper.rotors.omega_max
        kept = {name: [] for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "local_wind")}
        for step in range(PLANT_STEPS):
            stepper.step(hover + drawn.uniform(-0.05, 0.05, (stepper.rows, 4)))
            if step % PLANT_EVERY == PLANT_EVERY - 1:
                for name in ("qpos", "qvel", "ctrl", "qfrc_applied"):
                    kept[name].append(getattr(stepper.data, name).numpy().copy())
                if stepper.aero is not None:
                    kept["local_wind"].append(stepper.aero.local_wind.numpy().copy())
        trace.update({f"{combo_name(flags)}/{name}": np.asarray(values) for name, values in kept.items() if values})
    return trace


def hover_rollout(device, settings, replayed=False):
    """
    Fly QuadHover from a fixed seed with seeded random sticks, restarting the worlds that end and every other world.

    Args:
        device (str): Device of the environment.
        settings (dict): Arguments of QuadHover.
        replayed (bool): Whether to keep the start and every motor command, and fly on without the forced restart.
    Returns:
        trace (dict): Observation, reward, end flag, and state after each policy step.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    env = QuadHover(num_envs=HOVER_WORLDS, xml_file=str(MODEL), device=device, **settings)
    running = torch.ones(HOVER_WORLDS, dtype=torch.bool, device=device)
    env.reset_all(running)
    trace = {}
    commands = []
    if replayed:
        trace.update({f"start/{name}": value for name, value in
                      ((name, getattr(env._data_wp, name).numpy().copy()) for name in STATE_FIELDS)})
        launch = env._control.launch

        def launch_and_keep():
            launch()
            commands.append(env._fc.loop_motors.numpy().copy())
        env._control.launch = launch_and_keep
    drawn = torch.Generator().manual_seed(1)
    every_other = torch.arange(HOVER_WORLDS, device=device) % 2 == 0
    kept = {name: [] for name in ("obs", "reward", "absorbing", "qpos", "qvel")}
    for step in range(HOVER_STEPS):
        action = 0.4 * (2.0 * torch.rand(HOVER_WORLDS, 4, generator=drawn) - 1.0)
        obs, reward, absorbing, _ = env.step_all(running, action.to(device))
        for name, value in (("obs", obs), ("reward", reward), ("absorbing", absorbing), ("qpos", env._qpos()),
                            ("qvel", env._qvel())):
            kept[name].append(value.detach().cpu().numpy().copy())
        if step == HOVER_RESTART and not replayed:
            absorbing = absorbing | every_other
        if absorbing.any():
            env.reset_all(absorbing)
    env.stop()
    trace.update({name: np.asarray(values) for name, values in kept.items()})
    if replayed:
        trace["motors"] = np.asarray(commands)
    return trace


def hover_rollouts(device):
    """
    Fly every hover variant.

    Args:
        device (str): Device of the environments.
    Returns:
        trace (dict): Trace of each variant under its name.
    """
    trace = {}
    for name, settings in HOVER_VARIANTS.items():
        flown = hover_rollout(device, settings, replayed=name == REPLAYED)
        trace.update({f"{name}/{key}": value for key, value in flown.items()})
    return trace


def hover_replay(device, recorded):
    """
    Fly the motor commands of the replayed hover rollout on the physics alone.

    Args:
        device (str): Warp device to run on.
        recorded (dict): Trace of hover_rollouts with the start and the motor commands.
    Returns:
        trace (dict): Joint positions and velocities after each policy step.
    """
    start = {name: recorded[f"{REPLAYED}/start/{name}"] for name in STATE_FIELDS}
    flags = {flag: bool(HOVER_VARIANTS[REPLAYED].get(f"aero_{flag}", False)) for flag in FLAGS}
    stepper = PlantStepper(MODEL, HOVER_WORLDS, device=device, **flags)
    stepper.set_state(start)
    motors = recorded[f"{REPLAYED}/motors"]
    per_step = len(motors) // HOVER_STEPS
    kept = dict(qpos=[], qvel=[])
    for step, command in enumerate(motors):
        stepper.step(command)
        if step % per_step == per_step - 1:
            kept["qpos"].append(stepper.data.qpos.numpy().copy())
            kept["qvel"].append(stepper.data.qvel.numpy().copy())
    return {name: np.asarray(values) for name, values in kept.items()}


def devices():
    """
    List the devices traces are recorded on.

    Returns:
        devices (list): The CPU, which is bit-reproducible by design, and the first CUDA device when there is one.
    """
    return ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def device_tag(device):
    """
    Name the fixture of a device.

    Args:
        device (str): Device name of Warp.
    Returns:
        tag (str): cpu or cuda.
    """
    return device.split(":")[0]


def all_traces(device):
    """
    Work out every trace one device records.

    Args:
        device (str): Device to run on.
    Returns:
        traces (dict): Each trace of TRACES by its name.
    """
    made = dict(rotor_aero=rotor_aero, plant_rollout=plant_rollout, hover_rollout=hover_rollouts)
    return {name: made[name](device) for name in TRACES[device_tag(device)]}


def record():
    """Record every trace twice, refuse any that differs between the two, and write the fixtures."""
    FIXTURES.mkdir(exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    meta = dict(
        model=str(MODEL.relative_to(ROOT)), fingerprint=fingerprint(model),
        commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip(),
        versions=dict(mujoco=mujoco.__version__, mujoco_warp=mjw.__version__, warp=wp.__version__,
                      torch=torch.__version__, numpy=np.__version__),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        recorded={},
    )
    first, again = rotor_law(), rotor_law()
    check_same(first, again, "rotor_law")
    np.savez_compressed(FIXTURES / "golden_rotor_law.npz", **first)
    meta["recorded"]["rotor_law"] = ["cpu"]
    for device in devices():
        first, again = all_traces(device), all_traces(device)
        for name in first:
            check_same(first[name], again[name], f"{name} on {device}")
            np.savez_compressed(FIXTURES / f"golden_{name}_{device_tag(device)}.npz", **first[name])
            meta["recorded"].setdefault(name, []).append(device_tag(device))
    with np.load(FIXTURES / "golden_hover_rollout_cpu.npz") as fixture:
        recorded = dict(fixture)
    replay = hover_replay("cpu", recorded)
    if any(not np.array_equal(replay[name], recorded[f"{REPLAYED}/{name}"]) for name in replay):
        raise AssertionError("the physics alone does not fly the motor commands of the hover rollout again")
    meta["recorded"]["hover_replay"] = ["cpu"]
    META.write_text(json.dumps(meta, indent=2) + "\n")


def check_same(first, again, label):
    """
    Refuse a trace that two runs do not repeat bit for bit.

    Args:
        first (dict): Trace of the first run.
        again (dict): Trace of the second run.
        label (str): Name of the trace in the error.
    """
    differ = [key for key in first if not np.array_equal(first[key], again[key])]
    if differ:
        raise AssertionError(f"{label} is not repeatable: {differ[:5]}")


if __name__ == "__main__":
    record()
