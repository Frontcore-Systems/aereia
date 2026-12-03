"""One scene with several copies of the quadcopter."""
import mujoco

from .params import ROOT_BODY


def drone_prefix(drone):
    """
    Name what every part of one drone starts with in the scene.

    Args:
        drone (int): Number of the drone from 0.
    Returns:
        prefix (str): Nothing for drone 0 and like drone_1/ for the others.
    """
    return "" if drone == 0 else f"drone_{drone}/"


def scene_spec(xml_file, drones, offsets=None, contact=True):
    """
    Read a scene with one quadcopter and attach prefixed copies of it.

    Args:
        xml_file (str): Scene file with one quadcopter.
        drones (int): Number of quadcopters in the scene.
        offsets (list, None): Place of each drone relative to drone 0 in m or None to stack them.
        contact (bool): Whether the drones can touch each other.
    Returns:
        spec (mujoco.MjSpec): Scene to compile.
    """
    if drones < 1:
        raise ValueError(f"a scene needs at least one drone, got {drones}")
    if not hasattr(mujoco, "MjSpec"):
        raise RuntimeError("several drones in one scene need MuJoCo 3.2 or newer, which can attach a body")
    spec = mujoco.MjSpec.from_file(str(xml_file))
    roots = [spec.body(ROOT_BODY)]
    if roots[0] is None:
        raise ValueError(f"the scene has no body named {ROOT_BODY!r} to copy")
    for drone in range(1, drones):
        # Each copy needs a fresh read since a body can be attached only once
        copy = mujoco.MjSpec.from_file(str(xml_file))
        frame = spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0] if offsets is None else list(offsets[drone]))
        roots.append(frame.attach_body(copy.body(ROOT_BODY), drone_prefix(drone), ""))
    if not contact and drones > 1:
        for root in roots:
            for geom in root.find_all("geom"):
                # A geom without affinity still meets the floor because the floor touches everything
                geom.conaffinity = 0
    return spec


def build_scene(xml_file, drones, offsets=None, contact=True):
    """
    Compile the scene of several quadcopters.

    Args:
        xml_file (str): Scene file with one quadcopter.
        drones (int): Number of quadcopters in the scene.
        offsets (list, None): Place of each drone relative to drone 0 in m or None to stack them.
        contact (bool): Whether the drones can touch each other.
    Returns:
        model (mujoco.MjModel): Model with the drones one after the other in the state and the controls.
    """
    return scene_spec(xml_file, drones, offsets, contact).compile()
