"""Rotor induced velocity in descent after the vortex ring state model of Johnson, worked out on the host."""
from functools import lru_cache

import numpy as np

from .params import VRS_GRID, VRS_MODEL


def momentum(axial, in_plane, upper=True):
    """
    Solve the momentum theory of forward flight, v = 1 / sqrt(Vx² + (Vz + v)²), for the induced velocity.

    The source is Johnson TP-2005-213477.pdf, section Rotor Inflow, printed page 3. Every speed is over the hover
    induced velocity, and the axial speed is positive in climb as there.

    Args:
        axial (np.ndarray): Speed along the rotor axis Vz, positive in climb.
        in_plane (np.ndarray): Speed in the rotor plane Vx, zero or more.
        upper (bool): Whether the largest root is taken where there are several, or the smallest one.
    Returns:
        induced (np.ndarray): Induced velocity v.
    """
    axial, in_plane = np.broadcast_arrays(np.asarray(axial, dtype=np.float64), np.asarray(in_plane, np.float64))
    # The equation squared is v⁴ + 2 Vz v³ + (Vx² + Vz²) v² - 1 = 0, solved through its companion matrix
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
        axial (np.ndarray): Speed along the rotor axis Vz, positive in climb.
        in_plane (np.ndarray): Speed in the rotor plane Vx.
        induced (np.ndarray): Induced velocity v there.
    Returns:
        slope (np.ndarray): dv/dVz from the implicit derivative of the equation.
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

    The source is Johnson TP-2005-213477.pdf, table 3 on printed page 23 with the points of table 4 on page 24.
    The last segment ends at point E as the text on page 14 says, and the values at N and X are the ones of
    axial flow, which is the reading that gives figure 39. Every speed is over the hover induced velocity.

    Args:
        axial (float): Speed along the rotor axis Vz, positive in climb.
        in_plane (float): Speed in the rotor plane Vx, zero or more.
        model (dict, None): Points of the model, or None for VRS_MODEL.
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
            # The whole inflow is level at N and X, which is the stability boundary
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
        baseline (np.ndarray): Induced velocity of the baseline curve, one row per in-plane speed.
        added (np.ndarray): Inflow the vortex ring state adds, of the same shape.
    """
    rows, columns = np.linspace(*VRS_GRID["in_plane"]), np.linspace(*VRS_GRID["axial"])
    table = np.array([[inflow(z, x) for z in columns] for x in rows], dtype=np.float64)
    return table[..., 0].astype(np.float32), table[..., 1].astype(np.float32)
