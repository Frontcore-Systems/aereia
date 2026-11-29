"""Rotor aerodynamics of the quadcopter on the simulation device, one term per flag."""
import math

import mujoco
import numpy as np
import warp as wp

from .ground_rays import GroundRays
from .params import (AIR_DENSITY, GROUND, ROOT_BODY, ROTOR_AERO, ROTOR_RADIUS, ROTOR_SITES, VRS, VRS_GRID,
                     VRS_MODEL, WAKE)
from .rotor_wake import RotorWake
from .vrs_inflow import inflow_table

# Columns of the coefficient table, each with its nominal value in ROTOR_AERO, its factor in the randomizer, and
# the flag that draws the factor
COEFFICIENTS = (
    ("drag", "rotor_drag_scale", "flap"), ("inflow", "rotor_inflow_scale", "flap"),
    ("flap", "rotor_flap_scale", "flap"), ("thrust_decay", "thrust_decay_scale", "wake"),
    ("wake_turbulence", "wake_turbulence_scale", "wake"), ("vrs_inflow", "vrs_inflow_scale", "vrs"),
    ("vrs_fluctuation", "vrs_fluctuation_scale", "vrs"), ("ground_gain", "ground_gain_scale", "ground"),
)


@wp.func
def lookup(table: wp.array2d(dtype=float), row: float, column: float):
    """
    Read a table between its points.

    Args:
        table (wp.array2d): Values on an even grid.
        row (float): Place along the rows in grid steps.
        column (float): Place along the columns in grid steps.
    Returns:
        value (float): Value between the four points around the place, and at the edge beyond it.
    """
    r = wp.clamp(row, 0.0, float(table.shape[0] - 1) - 1.0e-4)
    c = wp.clamp(column, 0.0, float(table.shape[1] - 1) - 1.0e-4)
    i, j = int(r), int(c)
    u, v = r - float(i), c - float(j)
    return (1.0 - u) * ((1.0 - v) * table[i, j] + v * table[i, j + 1]) \
        + u * ((1.0 - v) * table[i + 1, j] + v * table[i + 1, j + 1])


@wp.kernel
def count_step(tick: wp.array(dtype=wp.int32)):
    """
    Count one physics step.

    Args:
        tick (wp.array): Physics steps since the environment was made.
    """
    tick[0] = tick[0] + 1


@wp.kernel
def rotor_drag_flap(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), wind: wp.array(dtype=wp.vec3),
                    local_wind: wp.array2d(dtype=wp.vec3), coefficients: wp.array2d(dtype=float),
                    hubs: wp.array(dtype=wp.vec3), drones: int, nq: int, nv: int, dofs: wp.vec4i, spin: wp.vec4,
                    wake: int, vrs: int, qfrc: wp.array2d(dtype=float)):
    """
    Write the rotor drag and the blade flapping moment of every drone onto its free joint.

    The source is 2306.04485v1.pdf, page 2. Equation 8 is the rotor drag D_i = -K eta_i v_ai with
    K = diag(k_d, k_d, k_z), and equation 9 is the flapping moment m_i = -k_flap eta_i v_ai x b_3. The sums f_a and
    m_a close section II-B, with the drag acting at the rotor hub. The paper leaves v_ai undefined, so it is the
    velocity of hub i less the wind there, in the body frame. Its thrust k_eta eta² is our k_thrust omega², and it
    uses no thrust coefficient that would need a mapping. The k_z entry stands for thrust lost to flow along the
    axis, so the wake of another drone and a descent are left out of it when the wake or the vortex ring state
    term works out that thrust itself.

    Args:
        qpos (wp.array2d): Joint positions of each world, with the drones one after the other.
        qvel (wp.array2d): Joint velocities of each world, with the drones one after the other.
        wind (wp.array): Wind of each world in the world frame in m/s.
        local_wind (wp.array2d): Wind added at each rotor of each drone and world in the world frame in m/s.
        coefficients (wp.array2d): k_d and k_z in N s²/(rad m) and k_flap in N s²/rad of each drone and world.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone, with its place at entries 0 to 2 and its attitude at 3 to 6.
        nv (int): Joint velocities of one drone, with its velocity in m/s at 0 to 2 and its rates in rad/s at 3 to 5.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor, where plus one is counter-clockwise from above.
        wake (int): One when the wake term changes the thrust in the wind of other drones.
        vrs (int): One when the vortex ring state term changes the thrust in descent.
        qfrc (wp.array2d): Applied force in N in the world frame and moment in N m in the body frame on the free
            joint of each drone, world after world.
    """
    i = wp.tid()
    world = i / drones
    drone = i - world * drones
    first, start = drone * nv, drone * nq
    # MuJoCo keeps the scalar part of the attitude first and Warp keeps it last
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    velocity = wp.quat_rotate_inv(attitude, wp.vec3(qvel[world, first], qvel[world, first + 1],
                                                    qvel[world, first + 2]))
    rates = wp.vec3(qvel[world, first + 3], qvel[world, first + 4], qvel[world, first + 5])
    up = wp.vec3(0.0, 0.0, 1.0)
    force = wp.vec3(0.0, 0.0, 0.0)
    moment = wp.vec3(0.0, 0.0, 0.0)
    for m in range(4):
        eta = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
        calm = velocity + wp.cross(rates, hubs[m]) - wp.quat_rotate_inv(attitude, wind[world])
        air = calm - wp.quat_rotate_inv(attitude, local_wind[i, m])
        along = air[2]
        if wake == 1:
            along = calm[2]
        if vrs == 1 and along < 0.0:
            along = 0.0
        drag = -eta * wp.vec3(coefficients[i, 0] * air[0], coefficients[i, 0] * air[1], coefficients[i, 1] * along)
        force += drag
        moment += wp.cross(hubs[m], drag) - coefficients[i, 2] * eta * wp.cross(air, up)
    pushed = wp.quat_rotate(attitude, force)
    for axis in range(3):
        qfrc[world, first + axis] = pushed[axis]
        qfrc[world, first + 3 + axis] = moment[axis]


@wp.kernel
def rotor_thrust(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), wind: wp.array(dtype=wp.vec3),
                 local_wind: wp.array2d(dtype=wp.vec3), coefficients: wp.array2d(dtype=float),
                 running: wp.array(dtype=wp.int32), tick: wp.array(dtype=wp.int32), hubs: wp.array(dtype=wp.vec3),
                 baseline: wp.array2d(dtype=float), added: wp.array2d(dtype=float),
                 distance: wp.array2d(dtype=float), drones: int, nq: int, nv: int, nu: int, dofs: wp.vec4i,
                 spin: wp.vec4, k_thrust: float, hover_gain: float, radius: float, dt: float, wake: int, vrs: int,
                 ground: int, wake_low: float, wake_high: float, grid: wp.vec4, inflow_gain: float, kappa: float,
                 peak: float, vrs_low: float, vrs_high: float, noise_rate: float, coefficient: float, reach: float,
                 fade: float, lowest: float, cap: float, noise: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float)):
    """
    Write the thrust of every rotor of every running drone, changed by the wake, the descent, and the ground.

    Wake, AeroDynamicModeling.pdf equation 6 on page 3. The thrust changes by -b_v v_on omega² in a flow v_on from
    above, which here is the wind of the other wakes along the rotor axis. The bounds are the ones of the task.

    Descent, Johnson TP-2005-213477.pdf. The induced velocity v comes from table 3 on printed page 23 as
    v = kappa (v_base + f dv), printed page 14, read from a table over Vx and Vz in hover induced velocities
    v_h = sqrt(T / (2 rho A)), with Vz positive in climb. Its thrust coefficient is ours, C_T = T / (rho A (Omega R)²).
    Johnson gives no thrust for a rotor of fixed pitch, so the thrust follows the inflow through the disc in a line,
    as his blade element relation on printed page 3 does, T / T_0 = 1 - s ((Vz + v) - (Vz + v) of level flight).
    The slope s = 2 k_z / sqrt(2 rho A k_thrust) makes it meet the k_z term of RotorPy at the hover, and it is a
    choice of this code. So is the thrust noise, which grows with the inflow the vortex ring state adds.

    Ground, AFM_TR_11-17.pdf. Equation 3 on page 5 is T_IGE / T_OGE = 1 / (1 - (cos chi / (4 Z / R))²) with the
    wake angle of equation 7 on page 6, cos chi = (2 / C_T) (sqrt(mu⁴ + C_T² / 4) - mu²), and equation 2 on page 4
    keeps Z / R above 0.25. The hover limit of its equation 4 shows its C_T is twice ours, 2 T / (rho A (Omega R)²).

    Args:
        qpos (wp.array2d): Joint positions of each world, with the drones one after the other.
        qvel (wp.array2d): Joint velocities of each world, with the drones one after the other.
        wind (wp.array): Wind of each world in the world frame in m/s.
        local_wind (wp.array2d): Wind of the other wakes at each rotor in the world frame in m/s.
        coefficients (wp.array2d): Coefficients of each drone and world, in the order of COEFFICIENTS.
        running (wp.array): One for each drone and world that is running. The others keep their controls.
        tick (wp.array): Physics steps since the environment was made.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        baseline (wp.array2d): Induced velocity of the baseline curve of Johnson over v_h, by Vx and Vz.
        added (wp.array2d): Inflow the vortex ring state adds over v_h, by Vx and Vz.
        distance (wp.array2d): Distance from each rotor to the ground along its axis in m, minus one for none.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        nv (int): Joint velocities of one drone.
        nu (int): Controls of one drone.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor.
        k_thrust (float): Thrust in N per rad²/s².
        hover_gain (float): Hover induced velocity per rotor speed in m/rad, sqrt(k_thrust / (2 rho A)).
        radius (float): Rotor radius in m.
        dt (float): Physics step in s.
        wake (int): One when the wake term is on.
        vrs (int): One when the vortex ring state term is on.
        ground (int): One when the ground effect term is on.
        wake_low (float): Lowest thrust factor of the wake term.
        wake_high (float): Highest thrust factor of the wake term.
        grid (wp.vec4): Lowest Vx, grid steps per unit of Vx, lowest Vz, and grid steps per unit of Vz of the tables.
        inflow_gain (float): Slope s per unit of k_z, 2 / sqrt(2 rho A k_thrust).
        kappa (float): Inflow factor of Johnson.
        peak (float): Largest inflow the vortex ring state adds over v_h, which scales its thrust noise.
        vrs_low (float): Lowest thrust factor of the vortex ring state term.
        vrs_high (float): Highest thrust factor of the vortex ring state term.
        noise_rate (float): Rate of the thrust noise as omega R / v_h.
        coefficient (float): Thrust coefficient of the ground effect source, 2 k_thrust / (rho pi R⁴).
        reach (float): Height in rotor radii beyond which the ground adds nothing.
        fade (float): Rotor radii below the reach over which the gain fades out.
        lowest (float): Lowest height in rotor radii the ratio is worked out for.
        cap (float): Highest thrust ratio of the ground effect.
        noise (wp.array2d): Thrust noise of each rotor with a spread of one, kept between the steps.
        ctrl (wp.array2d): Four speed commands in rad/s and four thrusts in N for each drone, world after world.
    """
    i = wp.tid()
    if running[i] == 0:
        return
    world = i / drones
    drone = i - world * drones
    first, start = drone * nv, drone * nq
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    velocity = wp.quat_rotate_inv(attitude, wp.vec3(qvel[world, first], qvel[world, first + 1],
                                                    qvel[world, first + 2]))
    rates = wp.vec3(qvel[world, first + 3], qvel[world, first + 4], qvel[world, first + 5])
    blows = wp.quat_rotate_inv(attitude, wind[world])
    for m in range(4):
        omega = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
        factor = float(1.0)
        # A rotor that barely turns has no hover induced velocity to measure the flow with
        if omega > 1.0:
            hover = hover_gain * omega
            air = velocity + wp.cross(rates, hubs[m]) - blows
            across = wp.sqrt(air[0] * air[0] + air[1] * air[1])
            random = wp.rand_init(tick[0], i * 4 + m)
            if wake == 1:
                felt = wp.quat_rotate_inv(attitude, local_wind[i, m])
                changed = 1.0 - coefficients[i, 3] * (-felt[2]) / k_thrust
                changed += coefficients[i, 4] * wp.min(wp.length(felt) / hover, 1.0) * wp.randn(random)
                factor *= wp.clamp(changed, wake_low, wake_high)
            if vrs == 1:
                # The noise is kept going in every state, so it is there when the rotor enters the vortex ring
                keep = wp.max(1.0 - noise_rate * hover / radius * dt, 0.0)
                noise[i, m] = keep * noise[i, m] + wp.sqrt(1.0 - keep * keep) * wp.randn(random)
                if air[2] < 0.0:
                    row = (across / hover - grid[0]) * grid[1]
                    column = (air[2] / hover - grid[2]) * grid[3]
                    more = coefficients[i, 5] * lookup(added, row, column)
                    through = air[2] / hover + kappa * (lookup(baseline, row, column) + more)
                    level = kappa * lookup(baseline, row, -grid[2] * grid[3])
                    changed = 1.0 - coefficients[i, 1] * inflow_gain * (through - level)
                    changed += coefficients[i, 6] * more / peak * noise[i, m]
                    factor *= wp.clamp(changed, vrs_low, vrs_high)
            if ground == 1:
                height = distance[world, drone * 4 + m] / radius
                if height >= 0.0 and height < reach:
                    advance = across / (omega * radius)
                    lean = 2.0 / coefficient * (wp.sqrt(advance * advance * advance * advance
                                                        + 0.25 * coefficient * coefficient) - advance * advance)
                    image = lean / (4.0 * wp.max(height, lowest))
                    ratio = 1.0 / wp.max(1.0 - image * image, 1.0 / cap)
                    near = wp.min((reach - height) / fade, 1.0)
                    factor *= 1.0 + coefficients[i, 7] * (ratio - 1.0) * near
        ctrl[world, drone * nu + 4 + m] = k_thrust * omega * omega * factor


class RotorAero:
    """Runs the terms of the rotor aerodynamics that are on as kernels before each physics step."""

    def __init__(self, model, model_wp, data, rotors, layout, rows, running, timestep, flap=False, wake=False,
                 vrs=False, ground=False):
        """
        Args:
            model (mujoco.MjModel): Model whose first drone gives the places of the rotor hubs.
            model_wp (mujoco_warp.Model): Model of the simulation, whose wind of each world is read.
            data (mujoco_warp.Data): Data of the simulation. Its qpos and qvel are read, and its qfrc_applied and
                its thrust controls are written.
            rotors (Rotors): Rotor model that holds the constants, the places of the rotor speeds, and the spins.
            layout (DroneLayout): Where each drone lies in the state and the controls.
            rows (int): Number of drones in all worlds together.
            running (wp.array): One for each drone and world that is running.
            timestep (float): Physics step in s.
            flap (bool): Whether the rotor drag and the blade flapping of RotorPy are on.
            wake (bool): Whether the rotors feel the wakes of the other drones of their world.
            vrs (bool): Whether the vortex ring state model changes the thrust in descent.
            ground (bool): Whether the ground effect changes the thrust near the floor.
        """
        device = data.qvel.device
        self.flags = dict(flap=bool(flap), wake=bool(wake), vrs=bool(vrs), ground=bool(ground))
        # Nominal coefficients, which the factors of the randomizer multiply
        self.nominal = tuple(ROTOR_AERO[name] for name, _, _ in COEFFICIENTS)
        self.coefficients = wp.array(np.tile(np.asarray(self.nominal, dtype=np.float32), (rows, 1)), dtype=float,
                                     device=device)
        self._table = wp.to_torch(self.coefficients)
        # Wind the wakes of other drones add at each rotor in m/s, which is none until a wake writes it
        self.local_wind = wp.zeros((rows, 4), dtype=wp.vec3, device=device)
        self.hubs = wp.array(self.hub_places(model), dtype=wp.vec3, device=device)
        # Physics steps since the environment was made, which time the wake and seed the noise
        self.tick = wp.zeros(1, dtype=wp.int32, device=device)
        area = math.pi * ROTOR_RADIUS**2
        hover_gain = math.sqrt(rotors.k_thrust / (2.0 * AIR_DENSITY * area))
        dofs, spin = wp.vec4i(*rotors.dofs.tolist()), wp.vec4(*rotors.spin.tolist())
        # A wake needs another drone in the world to be felt
        self.wake = None
        if wake and layout.drones > 1:
            self.wake = RotorWake(model_wp, data, rotors, layout, rows, running, self.tick, self.hubs,
                                  self.local_wind, hover_gain, timestep)
        self.rays = GroundRays(model_wp, data, layout, rows, self.hubs) if ground else None
        self._launches = []
        if wake or vrs or ground:
            base, more = inflow_table() if vrs else (np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32))
            (x_low, x_high, x_count), (z_low, z_high, z_count) = VRS_GRID["in_plane"], VRS_GRID["axial"]
            grid = wp.vec4(x_low, (x_count - 1) / (x_high - x_low), z_low, (z_count - 1) / (z_high - z_low))
            # Inflow the model adds at point X in axial flow, where momentum theory gives 2
            peak = VRS_MODEL["inflow_x"] - (VRS_MODEL["z_x"] + 2.0)
            self.baseline = wp.array(base, dtype=float, device=device)
            self.added = wp.array(more, dtype=float, device=device)
            self.noise = wp.zeros((rows, 4), dtype=float, device=device)
            distance = self.rays.distance if ground else wp.full((1, 4), -1.0, dtype=float, device=device)
            self._launches.append(wp.launch(
                rotor_thrust, dim=rows,
                inputs=[data.qpos, data.qvel, model_wp.opt.wind, self.local_wind, self.coefficients, running,
                        self.tick, self.hubs, self.baseline, self.added, distance, layout.drones, layout.nq,
                        layout.nv, layout.nu, dofs, spin, rotors.k_thrust, hover_gain, ROTOR_RADIUS,
                        float(timestep), int(self.wake is not None), int(vrs), int(ground), *WAKE["thrust_clamp"], grid,
                        2.0 / math.sqrt(2.0 * AIR_DENSITY * area * rotors.k_thrust), VRS["kappa"], peak,
                        *VRS["thrust_clamp"], VRS["noise_rate"],
                        2.0 * rotors.k_thrust / (AIR_DENSITY * math.pi * ROTOR_RADIUS**4), GROUND["reach"],
                        GROUND["fade"], GROUND["lowest"], GROUND["cap"]],
                outputs=[self.noise, data.ctrl], device=device, record_cmd=True,
            ))
        if flap:
            self._launches.append(wp.launch(
                rotor_drag_flap, dim=rows,
                inputs=[data.qpos, data.qvel, model_wp.opt.wind, self.local_wind, self.coefficients, self.hubs,
                        layout.drones, layout.nq, layout.nv, dofs, spin, int(self.wake is not None), int(vrs)],
                outputs=[data.qfrc_applied], device=device, record_cmd=True,
            ))
        self._launches.append(wp.launch(count_step, dim=1, inputs=[self.tick], device=device, record_cmd=True))

    @property
    def scales(self):
        """
        Name the factors of the randomizer the terms that are on use.

        Returns:
            names (list): Names of the factors, each drawn for every drone every episode.
        """
        return [scale for _, scale, flag in COEFFICIENTS if self.flags[flag]]

    @staticmethod
    def hub_places(model):
        """
        Find the rotor hubs of the first drone and check that every rotor axis is the body z axis.

        Args:
            model (mujoco.MjModel): Model of the quadcopter.
        Returns:
            hubs (np.ndarray): Place of each rotor hub in the body frame in m.
        """
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        root = model.body(ROOT_BODY).id
        frame = data.xmat[root].reshape(3, 3)
        hubs = []
        for name in ROTOR_SITES:
            site = model.site(name).id
            axis = frame.T @ data.site_xmat[site].reshape(3, 3)[:, 2]
            if not np.allclose(axis, (0.0, 0.0, 1.0), atol=1e-6):
                raise ValueError(f"the rotor drag of RotorPy needs the axis of {name} along the body z axis")
            hubs.append(frame.T @ (data.site_xpos[site] - data.xpos[root]))
        return np.asarray(hubs, dtype=np.float32)

    def set_scales(self, values):
        """
        Take the factors of the randomizer into the coefficients, in place so a recorded reset can do it.

        Args:
            values (dict): Factors of the randomizer by name, one row per drone and world.
        """
        for column, (_, scale, flag) in enumerate(COEFFICIENTS):
            if self.flags[flag]:
                self._table[:, column].copy_(self.nominal[column] * values[scale][:, 0])

    def restart(self, world_mask):
        """
        Forget what the worlds that start anew left in the air.

        Args:
            world_mask (torch.Tensor): Whether each world starts anew.
        """
        if self.wake is not None:
            self.wake.restart(world_mask)

    def launch(self):
        """Launch the kernels of one physics step, which go into its CUDA graph."""
        if self.wake is not None:
            self.wake.launch()
        if self.rays is not None:
            self.rays.launch()
        for launch in self._launches:
            launch.launch()
