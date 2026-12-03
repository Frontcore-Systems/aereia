# aeriea

Physics of a 5 inch racing quadcopter for MuJoCo Warp. Motor commands go in, the next state comes out, for thousands of worlds at once on one GPU.

It holds the model of the frame, the rotor law, four terms of rotor aerodynamics, rays to the ground, and the Warp step that runs them in one CUDA graph. It has no flight controller and no sticks.

```
motor commands -> rotor law -> rotor aero -> MuJoCo Warp step -> state
```

## Installation

Python 3.10 or newer.

```bash
pip install -e ".[warp,test]"        # The package with MuJoCo Warp, PyTorch, pytest, and Gymnasium
pip install -e ".[warp,examples]"    # Adds Gymnasium for the hover environment
```

`numpy` and `mujoco` alone run the rotor law of the host with plain MuJoCo.

## Usage

```python
from pathlib import Path

import numpy as np

import aeriea
from aeriea.plant_stepper import PlantStepper

scene = Path(aeriea.__file__).parent / "robots" / "frame_a" / "mjcf" / "scene.xml"
stepper = PlantStepper(scene, worlds=1024, device="cuda:0", graph=True, flap=True, vrs=True, ground=True)
stepper.step(np.full((1024, 4), 0.35, np.float32))      # One step of 1 ms, every motor at 35 %
qpos = stepper.data.qpos.numpy()                         # One row per world
```

A controller that runs on the device writes `Plant.motors` itself and calls `Plant.launch` inside its own graph, so nothing goes to the host between steps.

## The interface

| part | what it is |
|---|---|
| `Plant.motors` | Command of each motor between 0 and 1, one row of four per drone and world, on the device |
| `Plant.running` | One for each drone that runs. The others keep their controls |
| `Plant.launch` | The rotor law, the rotor aerodynamics, and one MuJoCo Warp step, which a CUDA graph can record |
| `PlantStepper` | Builds a Plant and flies it from motor commands of the host, with one recorded step on CUDA |

The command of a motor is a speed command of `omega_max` times the command. A velocity servo turns the rotor with a time constant of 33 ms, and the thrust is `k_thrust` times the square of the speed the rotor has.

## Rotor aerodynamics

Each term is off by default and turned on by its flag.

| flag | term | source |
|---|---|---|
| `flap` | Rotor drag and blade flapping | RotorPy, coefficients scaled from the Hummingbird |
| `wake` | Wake of every rotor as particles, felt by the rotors of the other drones in its world | Kiran, Ayanian, and Breuer |
| `vrs` | Vortex ring state, which changes the thrust in descent | Johnson, NASA TP-2005-213477 |
| `ground` | Ground effect | Cheeseman and Bennett, with the forward flight form of Leishman |

`docs/physics.md` writes out every term with its equations and the source of each number.

## Rotor law

The kernel `write_controls` is the rotor law. The plant runs it. Three copies serve code that runs elsewhere, and each one gives the controls of the kernel to float32 rounding.

| copy | for | file |
|---|---|---|
| `Rotors.control` | Controllers on the host that fly a batch with PyTorch | `aeriea/rotors.py` |
| `RotorModel` | Plain MuJoCo on the CPU, with rotor speed commands in rad/s | `aeriea/rotor_model.py` |
| `RotorModelWarp` | One world of MuJoCo Warp, with rotor speed commands in rad/s | `aeriea/rotor_model_warp.py` |

## Examples

```bash
python examples/fly_waypoints.py            # A PD rate controller takes off and flies five points
python examples/fly_waypoints.py --aero     # The same with the rotor drag, the vortex ring state, and the ground effect
python examples/hover_env.py                # The hover task with the Gymnasium API
```

The PD rate controller flies to points. It does not race, and it knows nothing of gates.

## Model

`robots/frame_a` is the frame these numbers belong to. Its mass and inertia come from its meshes, so the meshes are part of the physics.

| convention | |
|---|---|
| Frame | x forward, y left, z up |
| Units | SI |
| Motors | Quad X: 1 rear right, 2 front right, 3 rear left, 4 front left |

## Files

| task | mechanism | file |
|---|---|---|
| Read where a term of the physics comes from | Its equations and sources | `docs/physics.md` |
| Change a constant of the physics | One params file | `aeriea/params.py` |
| Change the rotor law | The kernel `write_controls`, then its three copies | `aeriea/rotors.py`, `aeriea/rotor_model.py`, `aeriea/rotor_model_warp.py` |
| Change what one step runs | `Plant.launch` | `aeriea/plant.py` |
| Fly the physics from the host | `PlantStepper` | `aeriea/plant_stepper.py` |
| Change a term of the rotor aerodynamics | `RotorAero` and its kernels | `aeriea/rotor_aero.py` |
| Change the wake | `RotorWake` | `aeriea/rotor_wake.py` |
| Change the inflow of the vortex ring state | `inflow` and `inflow_table` | `aeriea/vrs_inflow.py` |
| Change the rays to the ground | `GroundRays` | `aeriea/ground_rays.py` |
| Put several drones in one world | `scene_spec` and `DroneLayout` | `aeriea/scene_builder.py`, `aeriea/drone_layout.py` |
| Find the scene file | `find_model`, with `QUAD_XML` | `aeriea/model.py` |
| Hash the numbers of a model | `fingerprint` | `aeriea/model.py` |
| Find the hover speed and throttle of a Betaflight-like controller | `hover_point` | `aeriea/hover_point.py` |

## Tests

```bash
python -m pytest tests
```

| check | file |
|---|---|
| The rotor law, the rotor aerodynamics, and the physics alone fly their golden traces bit for bit | `tests/test_golden.py` |
| The copies of the rotor law give the controls of the kernel | `tests/test_rotor_copies.py` |
| The package imports only the standard library, numpy, MuJoCo, MuJoCo Warp, Warp, and PyTorch | `tests/test_imports.py` |
| The vortex ring state model passes through the points of Johnson | `tests/test_vrs_inflow.py` |
| The examples fly as this README says | `tests/test_examples.py` |

The rollouts are traced on the CPU, since MuJoCo Warp steps on a CUDA device do not repeat bit for bit. The rotor aerodynamics are also traced on the GPU that recorded them, and skipped on any other. Record the traces again with `python tests/golden_traces.py`, and only after a change of the physics that has its own commit.

## Name

`aeriea` is a working name. It is the name in `pyproject.toml`, the folder of the package, and every import of it, always as this one word. A new name is one `sed` over the files and one move of the folder.

## License

Apache-2.0. The text is in `LICENSE`.
