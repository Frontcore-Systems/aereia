"""The package imports nothing but the standard library, its numerical stack, and itself."""
import ast
import sys
from pathlib import Path

import aeriea

PACKAGE = Path(aeriea.__file__).resolve().parent

# Packages outside the standard library the physics may import
ALLOWED = {"numpy", "mujoco", "mujoco_warp", "warp", "torch", PACKAGE.name}


def imported(path):
    """
    List the top packages a file imports by absolute name.

    Args:
        path (Path): Python file.
    Returns:
        found (set): Names of the top packages.
    """
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_the_physics_imports_no_flight_controller_and_no_training():
    outside = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        extra = imported(path) - ALLOWED - set(sys.stdlib_module_names) - {"__future__"}
        if extra:
            outside[str(path.relative_to(PACKAGE))] = sorted(extra)
    assert not outside, f"imports outside the numerical stack: {outside}"
