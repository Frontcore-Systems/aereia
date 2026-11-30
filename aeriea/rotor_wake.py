"""Wake of every rotor as particles that the rotors of the other drones of its world feel as wind."""
import math

import numpy as np
import warp as wp

from .params import ROTOR_RADIUS, WAKE

# Tick no particle was born at, far enough back that it is always past its lifetime
NEVER = -(2**30)


@wp.kernel
def wake_emit(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), wind: wp.array(dtype=wp.vec3),
              running: wp.array(dtype=wp.int32), tick: wp.array(dtype=wp.int32), hubs: wp.array(dtype=wp.vec3),
              drones: int, nq: int, nv: int, dofs: wp.vec4i, spin: wp.vec4, hover_gain: float, jet_gain: float,
              period: int, per_emission: int, ring: int, birth: wp.array2d(dtype=wp.int32),
              origin: wp.array2d(dtype=wp.vec3), velocity: wp.array2d(dtype=wp.vec3)):
    """
    Let every running rotor leave the particles of one emission in its ring, once every emission period.

    The source is 2507.09463v1.pdf. Its downwash is a jet along the vehicle axis in air at rest, with the half-width
    of equation 3 on page 6 and the centreline velocity of equation 4 on page 7, scaled by the induced velocity of
    equation 1 on page 5. It gives the jet no share of the velocity of the vehicle. So a particle starts at the
    rotor hub with the jet velocity alone, in the world frame, and stays behind a rotor that flies on. The jet
    starts with jet_gain times the induced velocity v_i down the rotor axis, which RotorWake.jet_gain works out.
    v_i solves the relation of Glauert the task gives, v_i = v_h² / sqrt(V² + v_i²), in closed form, with
    v_h = sqrt(T / (2 rho A)) from the thrust of now.

    Args:
        qpos (wp.array2d): Joint positions of each world, with the drones one after the other.
        qvel (wp.array2d): Joint velocities of each world, with the drones one after the other.
        wind (wp.array): Wind of each world in the world frame in m/s.
        running (wp.array): One for each drone and world that is running. The others emit nothing.
        tick (wp.array): Physics steps since the environment was made.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        nv (int): Joint velocities of one drone.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor.
        hover_gain (float): Hover induced velocity per rotor speed in m/rad, sqrt(k_thrust / (2 rho A)).
        jet_gain (float): Start speed of the jet over the induced velocity.
        period (int): Physics steps between two emissions.
        per_emission (int): Particles of one emission.
        ring (int): Particles one rotor keeps.
        birth (wp.array2d): Tick each particle of each world was emitted at.
        origin (wp.array2d): Place each particle was emitted at in m.
        velocity (wp.array2d): Velocity each particle was emitted with in m/s.
    """
    now = tick[0]
    if now % period != 0:
        return
    t = wp.tid()
    i = t / 4
    m = t - i * 4
    world = i / drones
    drone = i - world * drones
    first, start = drone * nv, drone * nq
    omega = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
    # A stopped rotor, like the one of a parked drone, has no wake
    if running[i] == 0 or omega < 1.0:
        return
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    place = wp.vec3(qpos[world, start], qpos[world, start + 1], qpos[world, start + 2])
    moving = wp.vec3(qvel[world, first], qvel[world, first + 1], qvel[world, first + 2])
    rates = wp.vec3(qvel[world, first + 3], qvel[world, first + 4], qvel[world, first + 5])
    hub = place + wp.quat_rotate(attitude, hubs[m])
    hub_velocity = moving + wp.quat_rotate(attitude, wp.cross(rates, hubs[m]))
    axis = wp.quat_rotate(attitude, wp.vec3(0.0, 0.0, 1.0))
    hover = hover_gain * omega
    air = wp.length_sq(hub_velocity - wind[world])
    induced = wp.sqrt(0.5 * (wp.sqrt(air * air + 4.0 * hover * hover * hover * hover) - air))
    thrown = -jet_gain * induced * axis
    head = ((now / period) * per_emission) % ring
    slot = (drone * 4 + m) * ring + head
    for j in range(per_emission):
        birth[world, slot + j] = now
        origin[world, slot + j] = hub
        velocity[world, slot + j] = thrown


@wp.kernel
def wake_wind(qpos: wp.array2d(dtype=float), tick: wp.array(dtype=wp.int32), hubs: wp.array(dtype=wp.vec3),
              drones: int, nq: int, period: int, per_emission: int, ring: int, dt: float, lifetime: float,
              spread: float, reach: float, merged: float, cut: float, birth: wp.array2d(dtype=wp.int32),
              origin: wp.array2d(dtype=wp.vec3), velocity: wp.array2d(dtype=wp.vec3),
              local_wind: wp.array2d(dtype=wp.vec3)):
    """
    Work out the wind the wakes of the other drones make at every rotor, once every emission period.

    The source is 2507.09463v1.pdf. A particle slows with the way s it has come as the centreline of a turbulent
    jet does in equation 4 on page 7, u = u_0 a / (s + a), where a is the distance to the virtual origin of table I.
    Its half-width grows as in equation 3 on page 6, r = S (s + a), which holds beyond the merge point z_m of that
    page alone. On the way to it figure 8 on page 6 shows a half-width that stays about the same, so it is held at
    its value of the merge point, r = S (max(s, z_m) + a). Across a steady jet the particles add up to the
    profile of equation 5 on page 7, u / (1 + (sqrt(2) - 1) xi²)² with xi the distance from the axis over r. For
    that each particle is felt with the same bracket to the power -5/2, times its share of the way along the jet.
    The paper fits one merged jet per vehicle, and here every rotor sheds its own particles and their winds add,
    which is a choice of this code.

    Args:
        qpos (wp.array2d): Joint positions of each world, with the drones one after the other.
        tick (wp.array): Physics steps since the environment was made.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        period (int): Physics steps between two emissions.
        per_emission (int): Particles of one emission, which lie evenly along the way of one period.
        ring (int): Particles one rotor keeps.
        dt (float): Physics step in s.
        lifetime (float): Age at which a particle is gone in s.
        spread (float): Growth of the half-width with the way, S.
        reach (float): Distance from the rotor to the virtual origin of its jet in m, a.
        merged (float): Distance from the virtual origin to the merge point in m, z_m + a.
        cut (float): Half-widths beyond which a particle is left out.
        birth (wp.array2d): Tick each particle of each world was emitted at.
        origin (wp.array2d): Place each particle was emitted at in m.
        velocity (wp.array2d): Velocity each particle was emitted with in m/s.
        local_wind (wp.array2d): Wind at each rotor of each drone and world in the world frame in m/s.
    """
    now = tick[0]
    if now % period != 0:
        return
    t = wp.tid()
    i = t / 4
    m = t - i * 4
    world = i / drones
    drone = i - world * drones
    start = drone * nq
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    here = wp.vec3(qpos[world, start], qpos[world, start + 1], qpos[world, start + 2]) \
        + wp.quat_rotate(attitude, hubs[m])
    blown = wp.vec3(0.0, 0.0, 0.0)
    # Time between two particles of one emission in s
    apart = dt * float(period) / float(per_emission)
    for other in range(drones):
        if other == drone:
            continue
        for k in range(4 * ring):
            slot = other * 4 * ring + k
            # The particles of one emission share a tick and lie one after the other along the way
            age = float(now - birth[world, slot]) * dt + float(k % per_emission) * apart
            if age >= lifetime:
                continue
            thrown = velocity[world, slot]
            speed = wp.length(thrown)
            if speed < 1.0e-3:
                continue
            way = wp.sqrt(reach * reach + 2.0 * speed * reach * age)
            centre = origin[world, slot] + thrown * ((way - reach) / speed)
            half = spread * wp.max(way, merged)
            away = wp.length_sq(here - centre) / (half * half)
            if away >= cut * cut:
                continue
            felt = 1.0 + 0.41421356 * away
            slowed = speed * reach / way
            # The particles lie slowed times apart along the jet, and 0.4827 is 3 sqrt(sqrt(2) - 1) / 4
            share = 0.4827 * slowed * apart / (half * felt * felt * wp.sqrt(felt))
            blown += share * (reach / way) * thrown
    local_wind[i, m] = blown


class RotorWake:
    """Keeps the wake particles of every rotor and turns them into the wind at the rotors of the other drones."""

    def __init__(self, model_wp, data, rotors, layout, rows, running, tick, hubs, local_wind, hover_gain, timestep):
        """
        Args:
            model_wp (mujoco_warp.Model): Model of the simulation, whose wind of each world is read.
            data (mujoco_warp.Data): Data of the simulation, whose qpos and qvel are read.
            rotors (Rotors): Rotor model that holds the places of the rotor speeds and the spin directions.
            layout (DroneLayout): Where each drone lies in the state.
            rows (int): Number of drones in all worlds together.
            running (wp.array): One for each drone and world that is running.
            tick (wp.array): Physics steps since the environment was made.
            hubs (wp.array): Place of the four rotor hubs in the body frame in m.
            local_wind (wp.array2d): Wind at each rotor of each drone and world, which this class writes.
            hover_gain (float): Hover induced velocity per rotor speed in m/rad.
            timestep (float): Physics step in s.
        """
        device = data.qvel.device
        worlds = rows // layout.drones
        period = max(int(round(WAKE["period"] / timestep)), 1)
        per_emission = int(WAKE["per_emission"])
        # Particles one rotor keeps, which is every emission of one lifetime
        self.ring = int(np.ceil(WAKE["lifetime"] / WAKE["period"])) * per_emission
        size = (worlds, layout.drones * 4 * self.ring)
        self.birth = wp.full(size, NEVER, dtype=wp.int32, device=device)
        self.origin = wp.zeros(size, dtype=wp.vec3, device=device)
        self.velocity = wp.zeros(size, dtype=wp.vec3, device=device)
        self._birth = wp.to_torch(self.birth)
        self._local = wp.to_torch(local_wind).view(worlds, -1)
        reach = WAKE["origin"] * WAKE["length"]
        dofs, spin = wp.vec4i(*rotors.dofs.tolist()), wp.vec4(*rotors.spin.tolist())
        self._emit = wp.launch(
            wake_emit, dim=rows * 4,
            inputs=[data.qpos, data.qvel, model_wp.opt.wind, running, tick, hubs, layout.drones, layout.nq,
                    layout.nv, dofs, spin, hover_gain, self.jet_gain(), period, per_emission, self.ring],
            outputs=[self.birth, self.origin, self.velocity], device=device, record_cmd=True,
        )
        self._wind = wp.launch(
            wake_wind, dim=rows * 4,
            inputs=[data.qpos, tick, hubs, layout.drones, layout.nq, period, per_emission, self.ring,
                    float(timestep), WAKE["lifetime"], WAKE["spread"], reach,
                    reach + WAKE["merge"] * WAKE["length"], WAKE["cut"], self.birth,
                    self.origin, self.velocity],
            outputs=[local_wind], device=device, record_cmd=True,
        )

    @staticmethod
    def jet_gain():
        """
        Work out the start speed of a jet over the induced velocity, so that the jet carries the thrust of its rotor.

        The source is 2507.09463v1.pdf. A jet with the profile of equation 5 on page 7,
        u_0 / (1 + (sqrt(2) - 1) xi²)², and the half-width r carries the momentum flux rho times the integral of u²
        over its area, which is rho pi u_0² r² / (3 (sqrt(2) - 1)). The thrust of a hovering rotor is
        T = 2 rho A v_i² with A = pi R², equation 1 on page 5. The two are equal for
        u_0 = v_i (R / r) sqrt(6 (sqrt(2) - 1)), with r the half-width at the rotor. That is 1.49 v_i here, where
        figures 7b and 9 show a peak of about 1.0 and the far wake of momentum theory has 2. A rotor that flies
        keeps the factor on its own v_i, which is a choice of this code.

        Returns:
            gain (float): Start speed of the jet over the induced velocity.
        """
        half = WAKE["spread"] * (WAKE["merge"] + WAKE["origin"]) * WAKE["length"]
        return math.sqrt(6.0 * (math.sqrt(2.0) - 1.0)) * ROTOR_RADIUS / half

    def restart(self, world_mask):
        """
        Forget the particles and the wind of the worlds that start anew, in place so a recorded reset can do it.

        Args:
            world_mask (torch.Tensor): Whether each world starts anew.
        """
        chosen = world_mask.unsqueeze(1)
        self._birth.masked_fill_(chosen, NEVER)
        self._local.masked_fill_(chosen, 0.0)

    def launch(self):
        """Launch the two kernels of one physics step, which go into its CUDA graph."""
        self._emit.launch()
        self._wind.launch()
