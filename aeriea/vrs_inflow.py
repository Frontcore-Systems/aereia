"""Induced velocity of a rotor in descent after the vortex ring state model of Johnson."""
from functools import lru_cache

import numpy as np

from .params import VRS_GRID, VRS_MODEL


def momentum(axial, in_plane, upper=True):
    """
    Solve the momentum theory of forward flight for the induced velocity.

    Args:
        axial (np.ndarray): Speed along the rotor axis in hover induced velocities that is positive in climb.
        in_plane (np.ndarray): Speed in the rotor plane in hover induced velocities.
        upper (bool): Whether to take the largest root instead of the smallest.
    Returns:
        induced (np.ndarray): Induced velocity in hover induced velocities.
    """
    axial, in_plane = np.broadcast_arrays(np.asarray(axial, dtype=np.float64), np.asarray(in_plane, np.float64))
    # The squared equation is a quartic in the induced velocity solved through its companion matrix
    companion = np.zeros(axial.shape + (4, 4))
    companion[..., 1, 0] = companion[..., 2, 1] = companion[..., 3, 2] = 1.0
    companion[..., 0, 3] = 1.0
    companion[..., 2, 3] = -(in_plane**2 + axial**2)
    companion[..., 3, 3] = -2.0 * axial
    roots = np.linalg.eigvals(companion)
    real = np.where((np.abs(roots.imag) < 1e-6) & (roots.real > 0.0), roots.real, np.nan)
    return np.nanmax(real, axis=-1) if upper else np.nanmin(real, axis=-1)


def momentum_slope(axial, in_plane, induced):
    """
    Differentiate the momentum theory of forward flight by the axial speed.

    Args:
        axial (np.ndarray): Speed along the rotor axis in hover induced velocities that is positive in climb.
        in_plane (np.ndarray): Speed in the rotor plane in hover induced velocities.
        induced (np.ndarray): Induced velocity at that speed in hover induced velocities.
    Returns:
        slope (np.ndarray): Derivative of the induced velocity by the axial speed.
    """
    through = axial + induced
    return -induced * through / (in_plane**2 + through**2 + induced * through)


def cubic(rows, values):
    """
    Fit the coefficients of a polynomial to conditions on its value and slope.

    Args:
        rows (list): One row of the linear system per condition.
        values (list): Right side of each condition.
    Returns:
        coefficients (np.ndarray): Coefficients of the polynomial.
    """
    return np.linalg.solve(np.asarray(rows, dtype=np.float64), np.asarray(values, dtype=np.float64))


def inflow(axial, in_plane, model=None):
    """
    Work out the induced velocity of a rotor with the algorithm of table 3 of Johnson.

    Args:
        axial (float): Speed along the rotor axis in hover induced velocities that is positive in climb.
        in_plane (float): Speed in the rotor plane in hover induced velocities.
        model (dict, None): Points of the model or None for VRS_MODEL.
    Returns:
        baseline (float): Induced velocity of the baseline curve.
        added (float): Inflow the vortex ring state adds to it.
    """
    m = VRS_MODEL if model is None else model
    z, x = float(axial), float(in_plane)
    if z >= 0.0 or x >= m["x_c"]:
        baseline = float(momentum(z, x, upper=z > -1.9))
    else:
        z_a = m["z_a"] + 0.2 * (x / m["x_c"])**2
        z_b = m["z_b"] + 0.2 * (x / m["x_c"])**2
        if x / m["x_c"] > 0.5:
            z_b = z_b + 0.7 * (z_a - z_b) * (2.0 * x / m["x_c"] - 1.0)**3
        if z_b < z < z_a:
            v_a, v_b = float(momentum(z_a, x, True)), float(momentum(z_b, x, False))
            b, c, d = cubic([[z_a, z_a**2, z_a**3], [1.0, 2.0 * z_a, 3.0 * z_a**2], [z_b, z_b**2, z_b**3]],
                            [v_a, momentum_slope(z_a, x, v_a), v_b])
            baseline = b * z + c * z**2 + d * z**3
        else:
            baseline = float(momentum(z, x, upper=z >= z_a))
    added = 0.0
    if z < 0.0 and x < m["x_m"]:
        left = 1.0 - (x / m["x_m"])**2
        z_d = m["z_d"]
        z_n = 0.5 * (m["z_n"] + m["z_x"]) + 0.5 * (m["z_n"] - m["z_x"]) * left**0.2
        z_x = 0.5 * (m["z_n"] + m["z_x"]) - 0.5 * (m["z_n"] - m["z_x"]) * left**1.5
        z_e = m["z_e"] + (z_x - m["z_x"])
        if z_e < z < z_d:
            fade = (1.0 - (x / m["x_m"])**6)**0.5
            # The inflow of axial momentum theory at N and X is what the model lifts to its own values there
            at_n = (m["inflow_n"] - (m["z_n"] + float(momentum(m["z_n"], 0.0)))) * fade
            at_x = (m["inflow_x"] - (m["z_x"] + float(momentum(m["z_x"], 0.0)))) * fade
            # The whole inflow is level at the stability boundary N and X
            slope_n = -(1.0 + momentum_slope(z_n, x, float(momentum(z_n, x))))
            slope_x = -(1.0 + momentum_slope(z_x, x, float(momentum(z_x, x))))
            value = lambda at: [1.0, at, at**2, at**3]  # noqa: E731
            slope = lambda at: [0.0, 1.0, 2.0 * at, 3.0 * at**2]  # noqa: E731
            if z >= z_n:
                k = cubic([value(z_d), slope(z_d), value(z_n), slope(z_n)], [0.0, 0.0, at_n, slope_n])
            elif z >= z_x:
                k = cubic([value(z_n), slope(z_n), value(z_x), slope(z_x)], [at_n, slope_n, at_x, slope_x])
            else:
                k = np.concatenate([[0.0], cubic([value(z_x)[1:], slope(z_x)[1:], value(z_e)[1:]],
                                                 [at_x, slope_x, 0.0])])
            added = float(np.dot(k, value(z)))
    return baseline, added


@lru_cache(maxsize=1)
def inflow_table():
    """
    Tabulate the model over the in-plane and the axial speed of VRS_GRID for the lookup on the device.

    Returns:
        baseline (np.ndarray): Induced velocity of the baseline curve with one row per in-plane speed.
        added (np.ndarray): Inflow the vortex ring state adds in the same shape.
    """
    rows, columns = np.linspace(*VRS_GRID["in_plane"]), np.linspace(*VRS_GRID["axial"])
    table = np.array([[inflow(z, x) for z in columns] for x in rows], dtype=np.float64)
    return table[..., 0].astype(np.float32), table[..., 1].astype(np.float32)
