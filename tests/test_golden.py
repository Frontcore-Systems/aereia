"""The physics flies the golden traces bit for bit."""
import json

import mujoco
import numpy as np
import pytest
import torch

import golden_traces as golden

META = json.loads(golden.META.read_text())


def device_ready(device):
    """
    Skip a device the traces were not recorded on, or a GPU other than the one that recorded them.

    Args:
        device (str): Device name of Warp.
    """
    if device == "cpu":
        return
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    if torch.cuda.get_device_name(0) != META["gpu"]:
        pytest.skip(f"the CUDA traces were recorded on {META['gpu']}, and a GPU of another kind rounds otherwise")


def load(name, device):
    """
    Read a fixture.

    Args:
        name (str): Name of the trace.
        device (str): Device name of Warp.
    Returns:
        trace (dict): Every array of the fixture by its key.
    """
    with np.load(golden.FIXTURES / f"golden_{name}_{golden.device_tag(device)}.npz") as fixture:
        return dict(fixture)


def assert_same(got, want):
    """
    Compare two traces bit for bit and name every key that differs.

    Args:
        got (dict): Trace of now.
        want (dict): Trace of the fixture.
    """
    assert sorted(got) == sorted(want)
    differ = {key: float(np.max(np.abs(got[key].astype(np.float64) - want[key])))
              for key in want if not np.array_equal(got[key], want[key])}
    assert not differ, f"{len(differ)} of {len(want)} arrays differ, largest gaps {dict(list(differ.items())[:8])}"


def test_the_model_is_the_one_the_traces_were_recorded_on():
    model = mujoco.MjModel.from_xml_path(str(golden.MODEL))
    assert golden.fingerprint(model) == META["fingerprint"], f"{META['model']} changed since {META['commit']}"


def test_every_copy_of_the_rotor_law_gives_its_golden_controls():
    with np.load(golden.FIXTURES / "golden_rotor_law.npz") as fixture:
        assert_same(golden.rotor_law(), dict(fixture))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_the_rotor_aerodynamics_give_their_golden_forces_for_every_combination_of_flags(device):
    device_ready(device)
    assert_same(golden.rotor_aero(device), load("rotor_aero", device))


def test_two_drones_on_the_physics_alone_fly_their_golden_rollout_for_every_combination_of_flags():
    assert_same(golden.plant_rollout("cpu"), load("plant_rollout", "cpu"))


def test_the_hover_environment_flies_its_golden_rollouts():
    assert_same(golden.hover_rollouts("cpu"), load("hover_rollout", "cpu"))


def test_the_physics_alone_flies_the_motor_commands_of_the_hover_rollout_to_the_same_states():
    recorded = load("hover_rollout", "cpu")
    replay = golden.hover_replay("cpu", recorded)
    assert_same(replay, {name: recorded[f"{golden.REPLAYED}/{name}"] for name in replay})
