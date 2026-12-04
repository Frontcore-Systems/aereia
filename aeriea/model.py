"""Find the scene file and hash the numbers of a model."""
import hashlib
import os
from pathlib import Path

import numpy as np

from .params import MODEL_REPOS

# Scene of the frame_a model that ships with this package
FRAME_A_SCENE = Path(__file__).resolve().parent / "robots" / "frame_a" / "mjcf" / "scene.xml"


def find_model(xml_file=None):
    """
    Find the scene file from the argument, QUAD_XML, the frame_a model of this package, or the repo next to this one.

    Args:
        xml_file (str, None): Path to the scene file or None to look for it.
    Returns:
        xml_file (str): Path to the scene file.
    """
    if xml_file is None:
        xml_file = os.environ.get("QUAD_XML")
    if xml_file is None and FRAME_A_SCENE.exists():
        # The model this package ships, which every copy elsewhere is byte-identical to
        xml_file = FRAME_A_SCENE
    if xml_file is None:
        root = Path(__file__).resolve().parents[2]
        for name in MODEL_REPOS:
            if (root / name / "mjcf" / "scene.xml").exists():
                xml_file = root / name / "mjcf" / "scene.xml"
                break
    if xml_file is None or not Path(xml_file).exists():
        raise FileNotFoundError("scene.xml not found; pass xml_file or set QUAD_XML")
    return str(xml_file)


def fingerprint(model):
    """
    Hash every number of a model except its names and paths and buffer size.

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
