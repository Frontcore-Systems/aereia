"""Find the scene file of the quadcopter, and hash the numbers of a model."""
import hashlib
import os
from pathlib import Path

import numpy as np

from .params import MODEL_REPOS


def find_model(xml_file=None):
    """
    Find the scene file from the argument, QUAD_XML, or the repo next to this one, in that order.

    Args:
        xml_file (str, None): Path to the scene file, or None to look for it.
    Returns:
        xml_file (str): Path to the scene file.
    """
    if xml_file is None:
        xml_file = os.environ.get("QUAD_XML")
    if xml_file is None:
        root = Path(__file__).resolve().parents[2]
        for name in MODEL_REPOS:
            if (root / name / "mjcf" / "scene.xml").exists():
                xml_file = root / name / "mjcf" / "scene.xml"
                break
    if xml_file is None or not Path(xml_file).exists():
        raise FileNotFoundError("scene.xml of inference-suite not found; pass xml_file or set QUAD_XML")
    return str(xml_file)


def fingerprint(model):
    """
    Hash every number of a model, leaving out names, file paths, and the size of its buffer.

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
