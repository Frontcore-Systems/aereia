# Aeriea - Aerodynamics Simulator in MuJoCo Warp for Reinforcement Learning Environment.

Basically what the title says. This is a custom-built MuJoCo flight stack used for the drone training of Frontcore Systems' `nimble`.

Details of the physics described in `docs/physics.md`

## Installation

```bash
pip install -e ".[warp,test]"        # The package with MuJoCo Warp, PyTorch, pytest, and Gymnasium
pip install -e ".[warp,examples]"    # Adds Gymnasium for the hover environment
```

## Examples

```bash
python examples/fly_waypoints.py            # A PD rate controller takes off and flies five points
python examples/fly_waypoints.py --aero     # The same with the rotor drag, the vortex ring state, and the ground effect
python examples/hover_env.py                # The hover task with the Gymnasium API
```

The PD rate controller flies to points. It does not race, and it knows nothing of gates.

## Rotor aerodynamics

It won't be a proper aerodynamics sim if we don't include some actual sources, aren't we?

| flag | term | source |
|---|---|---|
| `flap` | Rotor drag and blade flapping | RotorPy, coefficients scaled from the Hummingbird |
| `wake` | Wake of every rotor as particles, felt by the rotors of the other drones in its world | Kiran, Ayanian, and Breuer |
| `vrs` | Vortex ring state, which changes the thrust in descent | Johnson, NASA TP-2005-213477 |
| `ground` | Ground effect | Cheeseman and Bennett, with the forward flight form of Leishman |

Again, `docs/physics.md` writes out every term with its equations and the source of each number.

## Model

If you have your own custom model, put it in `robots`. This repo supports quadrotors and fixed wings. More to be added soon. 

## Tests

```bash
python -m pytest tests
```
For specific suites, these are the basic tests:

| check | file |
|---|---|
| The rotor law, the rotor aerodynamics, and the physics alone fly their golden traces bit for bit | `tests/test_golden.py` |
| The copies of the rotor law give the controls of the kernel | `tests/test_rotor_copies.py` |
| The package imports only the standard library, numpy, MuJoCo, MuJoCo Warp, Warp, and PyTorch | `tests/test_imports.py` |
| The vortex ring state model passes through the points of Johnson | `tests/test_vrs_inflow.py` |
| The examples fly as this README says | `tests/test_examples.py` |


## License

Apache-2.0. The text is in `LICENSE`.
