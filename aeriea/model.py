"""Find the scene file of inference-suite."""
import os
from pathlib import Path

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
