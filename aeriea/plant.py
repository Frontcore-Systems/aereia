"""Physics of the quadcopters on the device, from motor commands to the next state."""
import mujoco_warp
import torch
import warp as wp

from .rotor_aero import RotorAero
from .rotors import write_controls


class Plant:
    """Runs the rotor law, the rotor aerodynamics, and one MuJoCo Warp step from the motor commands on the device."""

    def __init__(self, model, model_wp, data, rotors, layout, timestep, motors=None, flap=False, wake=False,
                 vrs=False, ground=False):
        """
        Args:
            model (mujoco.MjModel): Model whose first drone gives the places of the rotor hubs.
            model_wp (mujoco_warp.Model): Model of the simulation, with one wind per world.
            data (mujoco_warp.Data): Data of the simulation, which every launch steps.
            rotors (Rotors): Rotor constants, the places of the rotor speeds, and the spins.
            layout (DroneLayout): Where each drone lies in the state and the controls.
            timestep (float): Physics step in s.
            motors (wp.array2d, None): Motor commands to read, or None to make a buffer of zeros.
            flap (bool): Whether the rotor drag and the blade flapping of RotorPy are on.
            wake (bool): Whether the rotors feel the wakes of the other drones of their world.
            vrs (bool): Whether the vortex ring state model changes the thrust in descent.
            ground (bool): Whether the ground effect changes the thrust near the floor.
        """
        device = data.qvel.device
        self.model_wp, self.data = model_wp, data
        rows = data.qvel.shape[0] * layout.drones
        # Command of each motor of each drone and world between 0 and 1, which a controller writes
        self.motors = wp.zeros((rows, 4), dtype=float, device=device) if motors is None else motors
        if tuple(self.motors.shape) != (rows, 4):
            raise ValueError(f"motors needs the shape {(rows, 4)}, got {tuple(self.motors.shape)}")
        # One for each drone and world that is running, which the others keep their controls
        self.running = wp.ones(rows, dtype=wp.int32, device=device)
        self._write = wp.launch(
            write_controls, dim=rows,
            inputs=[self.motors, data.qvel, self.running, layout.drones, layout.nv, layout.nu,
                    wp.vec4i(*rotors.dofs.tolist()), wp.vec4(*rotors.spin.tolist()), rotors.omega_max,
                    rotors.k_thrust],
            outputs=[data.ctrl], device=device, record_cmd=True,
        )
        aero = dict(flap=flap, wake=wake, vrs=vrs, ground=ground)
        self.aero = None
        if any(aero.values()):
            self.aero = RotorAero(model, model_wp, data, rotors, layout, rows, self.running, timestep, **aero)

    def set_running(self, mask):
        """
        Note which drones are running.

        Args:
            mask (torch.Tensor): Whether each drone and world is running.
        """
        wp.to_torch(self.running).copy_(mask.to(torch.int32))

    def controls(self):
        """Launch the rotor law and the rotor aerodynamics without a physics step."""
        self._write.launch()
        if self.aero is not None:
            self.aero.launch()

    def launch(self):
        """Launch the rotor law, the rotor aerodynamics, and one physics step, which a CUDA graph can record."""
        self.controls()
        mujoco_warp.step(self.model_wp, self.data)
