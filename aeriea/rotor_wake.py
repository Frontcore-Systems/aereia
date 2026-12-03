"""Wake of every rotor as particles that the rotors of the other drones of its world feel as wind."""
import math

import numpy as np
import warp as wp

from .params import ROTOR_RADIUS, WAKE

# Birth tick so far back that a particle born then is always past its lifetime
NEVER = -(2**30)


@wp.kernel
def wake_emit(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), wind: wp.array(dtype=wp.vec3),
              running: wp.array(dtype=wp.int32), tick: wp.array(dtype=wp.int32), hubs: wp.array(dtype=wp.vec3),
              drones: int, nq: int, nv: int, dofs: wp.vec4i, spin: wp.vec4, hover_gain: float, jet_gain: float,
              period: int, per_emission: int, ring: int, birth: wp.array2d(dtype=wp.int32),
              origin: wp.array2d(dtype=wp.vec3), velocity: wp.array2d(dtype=wp.vec3)):
    """
    Let every running rotor emit one batch of particles into its ring.

    Args:
        qpos (wp.array2d): Joint positions of each world with the drones one after the other.
        qvel (wp.array2d): Joint velocities of each world with the drones one after the other.
        wind (wp.array): Wind of each world in the world frame in m/s.
        running (wp.array): One for each drone and world that runs.
        tick (wp.array): Physics steps since the environment was made.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        nv (int): Joint velocities of one drone.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor.
        hover_gain (float): Hover induced velocity per rotor speed in m/rad.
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
    # A stopped rotor has no wake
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
    Work out the wind the wakes of the other drones make at every rotor.

    Args:
        qpos (wp.array2d): Joint positions of each world with the drones one after the other.
        tick (wp.array): Physics steps since the environment was made.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        period (int): Physics steps between two emissions.
        per_emission (int): Particles of one emission.
        ring (int): Particles one rotor keeps.
        dt (float): Physics step in s.
        lifetime (float): Age at which a particle is gone in s.
        spread (float): Growth S of the half-width with the way.
        reach (float): Distance a from the rotor to the virtual origin of its jet in m.
        merged (float): Distance from the virtual origin to the merge point in m.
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
            # Share of the way along the jet with the factor 0.4827 of docs/physics.md
            share = 0.4827 * slowed * apart / (half * felt * felt * wp.sqrt(felt))
            blown += share * (reach / way) * thrown
    local_wind[i, m] = blown


class RotorWake:
    """Keeps the wake particles of every rotor and turns them into the wind at the rotors of the other drones."""

    def __init__(self, model_wp, data, rotors, layout, rows, running, tick, hubs, local_wind, hover_gain, timestep):
        """
        Args:
            model_wp (mujoco_warp.Model): Model of the simulation.
            data (mujoco_warp.Data): Data of the simulation.
            rotors (Rotors): Rotor model that holds the places of the rotor speeds and the spin directions.
            layout (DroneLayout): Where each drone lies in the state.
            rows (int): Number of drones in all worlds together.
            running (wp.array): One for each drone and world that runs.
            tick (wp.array): Physics steps since the environment was made.
            hubs (wp.array): Place of the four rotor hubs in the body frame in m.
            local_wind (wp.array2d): Wind at each rotor of each drone and world in m/s.
            hover_gain (float): Hover induced velocity per rotor speed in m/rad.
            timestep (float): Physics step in s.
        """
        device = data.qvel.device
        worlds = rows // layout.drones
        period = max(int(round(WAKE["period"] / timestep)), 1)
        per_emission = int(WAKE["per_emission"])
        # Particles one rotor keeps over one lifetime of emissions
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
        Work out the start speed of a jet that carries the thrust of its rotor.

        Returns:
            gain (float): Start speed of the jet over the induced velocity.
        """
        half = WAKE["spread"] * (WAKE["merge"] + WAKE["origin"]) * WAKE["length"]
        return math.sqrt(6.0 * (math.sqrt(2.0) - 1.0)) * ROTOR_RADIUS / half

    def restart(self, world_mask):
        """
        Forget the particles and wind of the worlds that start anew.

        Args:
            world_mask (torch.Tensor): Whether each world starts anew.
        """
        chosen = world_mask.unsqueeze(1)
        self._birth.masked_fill_(chosen, NEVER)
        self._local.masked_fill_(chosen, 0.0)

    def launch(self):
        """Launch the two kernels of one physics step."""
        self._emit.launch()
        self._wind.launch()
