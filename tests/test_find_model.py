"""The scene finder falls back to the model this package ships."""
from pathlib import Path

from aeriea.model import FRAME_A_SCENE, find_model


def test_shipped_model_found(monkeypatch):
    """Without an argument or QUAD_XML, the shipped frame_a scene is found."""
    monkeypatch.delenv("QUAD_XML", raising=False)
    assert Path(find_model()) == FRAME_A_SCENE


def test_quad_xml_wins(monkeypatch, tmp_path):
    """QUAD_XML still overrides the shipped scene."""
    scene = tmp_path / "scene.xml"
    scene.write_text("<mujoco/>")
    monkeypatch.setenv("QUAD_XML", str(scene))
    assert find_model() == str(scene)
