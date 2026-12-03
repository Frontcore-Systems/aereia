"""Test the vortex ring state model against the points and curves of Johnson."""

import numpy as np
import pytest

from aeriea.params import VRS_GRID, VRS_MODEL
from aeriea.vrs_inflow import inflow, inflow_table

# Total inflow the curve of figure 39 passes through in vertical descent
FIGURE_39 = ((0.41, 1.24), (0.21, 1.12), (0.00, 1.005), (-0.21, 0.91), (-0.455, 0.85), (-0.61, 0.88), (-0.79, 0.96),
             (-1.00, 1.07), (-1.20, 1.18), (-1.40, 1.25), (-1.51, 1.26), (-1.60, 1.19), (-1.71, 0.96), (-2.30, -1.71),
             (-2.51, -2.01))
# Axial speed and total inflow of points N and X of figure 39 at three in-plane speeds
CIRCLES = {0.4: ((-0.47, 0.79), (-1.37, 1.16)), 0.6: ((-0.51, 0.70), (-1.22, 1.02)),
           0.8: ((-0.56, 0.54), (-1.06, 0.77))}


def total(axial, in_plane):
    """
    Add the axial speed and the induced velocity of the model.

    Args:
        axial (float): Speed along the rotor axis in hover induced velocities.
        in_plane (float): Speed in the rotor plane in hover induced velocities.
    Returns:
        inflow (float): Total inflow through the disc in hover induced velocities.
    """
    return axial + sum(inflow(axial, in_plane))


def test_vertical_descent_follows_the_model_curve_of_figure_39():
    for axial, read in FIGURE_39:
        assert total(axial, 0.0) == pytest.approx(read, abs=0.03)


def test_the_points_of_table_4_are_met():
    m = VRS_MODEL
    assert total(m["z_n"], 0.0) == pytest.approx(m["inflow_n"], abs=1e-9)
    assert total(m["z_x"], 0.0) == pytest.approx(m["inflow_x"], abs=1e-9)
    # The inflow is level at N and X at the ends of the unstable band
    for point in (m["z_n"], m["z_x"]):
        assert total(point + 1e-4, 0.0) - total(point - 1e-4, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert inflow(m["z_d"], 0.0)[1] == 0.0 and inflow(m["z_e"], 0.0)[1] == 0.0
    # The induced velocity peaks a little past X
    peak = max(sum(inflow(axial, 0.0)) for axial in np.linspace(-1.7, -1.4, 301))
    assert peak == pytest.approx(2.789, abs=2e-3)


def test_the_vortex_ring_shrinks_with_the_in_plane_speed_and_is_gone_at_point_m():
    for in_plane, ((z_n, at_n), (z_x, at_x)) in CIRCLES.items():
        assert total(z_n, in_plane) == pytest.approx(at_n, abs=0.02)
        assert total(z_x, in_plane) == pytest.approx(at_x, abs=0.02)
    rise = [total(z_x, x) - total(z_n, x) for x, ((z_n, _), (z_x, _)) in CIRCLES.items()]
    assert rise == sorted(rise, reverse=True) and rise[0] < 0.40
    for in_plane in (VRS_MODEL["x_m"], 1.2, 2.0):
        assert all(inflow(axial, in_plane)[1] == 0.0 for axial in np.linspace(-3.0, 0.5, 36))


def test_climb_and_fast_flight_are_momentum_theory():
    for axial, in_plane in ((0.5, 0.0), (0.0, 0.0), (1.0, 2.0), (-1.0, 1.5)):
        induced, more = inflow(axial, in_plane)
        assert more == 0.0
        assert induced == pytest.approx(1.0 / np.sqrt(in_plane**2 + (axial + induced)**2), rel=1e-9)


def test_the_table_holds_the_model_on_its_grid():
    baseline, added = inflow_table()
    rows, columns = np.linspace(*VRS_GRID["in_plane"]), np.linspace(*VRS_GRID["axial"])
    assert baseline.shape == added.shape == (len(rows), len(columns))
    # Near point M the cubic of the model dips a little below zero before it rises
    assert np.isfinite(baseline).all() and np.isfinite(added).all() and added.min() > -0.05
    for row, column in ((0, 125), (16, 300), (40, 200), (240, 400)):
        want = inflow(columns[column], rows[row])
        assert (baseline[row, column], added[row, column]) == pytest.approx(want, abs=1e-6)
