"""Flies the physics from motor commands of the host, one row per drone and world."""
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .drone_layout import DroneLayout
from .plant import Plant
from .rotors import Rotors
from .scene_builder import scene_spec

# Contacts and constraint rows per world and drone, as QuadBase sizes them
NCONMAX, NJMAX = 64, 512

# Data fields that hold the whole state between two physics steps
STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "qacc_warmstart", "time")


class PlantStepper:
    """Builds a Plant as QuadBase does and flies it from motor commands of the host."""

    def __init__(self, xml_file, worlds, drones=1, device="cpu", timestep=0.001, graph=False, **aero):
        """
        Args:
            xml_file (str): Scene file with one quadcopter.
            worlds (int): Number of worlds.
            drones (int): Quadcopters in each world.
            device (str): Warp device the physics runs on.
            timestep (float): Physics step in s.
            graph (bool): Whether a CUDA device replays one recorded physics step instead of launching every kernel.
            **aero (bool): Flags of RotorAero, which are flap, wake, vrs, and ground.
        """
        self.device = wp.get_device(device)
        self.worlds, self.drones, self.rows = worlds, drones, worlds * drones
        if drones > 1:
            self.model = scene_spec(xml_file, drones, contact=False).compile()
        else:
            self.model = mujoco.MjModel.from_xml_path(str(xml_file))
        self.model.opt.timestep = timestep
        with wp.ScopedDevice(self.device):
            self.model_wp = mjw.put_model(self.model)
            # QuadBase gives every world its own wind
            wind = np.tile(self.model.opt.wind, (worlds, 1)).astype(np.float32)
            self.model_wp.opt.wind = wp.array(wind, dtype=wp.vec3)
            self.data = mjw.make_data(self.model, nworld=worlds, nconmax=NCONMAX * drones, njmax=NJMAX * drones)
            self.layout = DroneLayout(self.model, drones)
            self.rotors = Rotors(self.model, wp.device_to_torch(self.device))
            self.plant = Plant(self.model, self.model_wp, self.data, self.rotors, self.layout, timestep, **aero)
        self.motors, self.running, self.aero = self.plant.motors, self.plant.running, self.plant.aero
        # One physics step recorded as a CUDA graph, or None to launch the kernels one by one
        self.graph = None
        if graph and self.device.is_cuda:
            with wp.ScopedDevice(self.device), wp.ScopedCapture(device=self.device) as capture:
                self.plant.launch()
            self.graph = capture.graph

    def state(self):
        """
        Read the whole state.

        Returns:
            state (dict): Copy of each field of STATE_FIELDS.
        """
        return {name: getattr(self.data, name).numpy().copy() for name in STATE_FIELDS}

    def set_state(self, state):
        """
        Write a state and work out what follows from it, such as the place of every geom.

        Args:
            state (dict): Fields of STATE_FIELDS to write, each with one row per world.
        """
        for name, value in state.items():
            getattr(self.data, name).assign(np.ascontiguousarray(value))
        with wp.ScopedDevice(self.device):
            mjw.forward(self.model_wp, self.data)

    def controls(self, motors):
        """
        Run the rotor law, and the rotor aerodynamics when one of its terms is on, without a physics step.

        Args:
            motors (np.ndarray): Output of the four motors of each drone and world between 0 and 1.
        """
        self.motors.assign(np.ascontiguousarray(motors, dtype=np.float32))
        with wp.ScopedDevice(self.device):
            self.plant.controls()

    def step(self, motors):
        """
        Run the rotor law, the rotor aerodynamics, and one physics step.

        Args:
            motors (np.ndarray): Output of the four motors of each drone and world between 0 and 1.
        """
        self.motors.assign(np.ascontiguousarray(motors, dtype=np.float32))
        with wp.ScopedDevice(self.device):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.plant.launch()
