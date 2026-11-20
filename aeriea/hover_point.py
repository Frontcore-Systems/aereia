"""Rotor speed and throttle stick at which the quadcopter hovers."""
import numpy as np

from .params import ROOT_BODY


def hover_point(model, fc):
    """
    Find the hover point of the model when Betaflight flies it.

    Args:
        model (mujoco.MjModel): Model of the quadcopter.
        fc (FlightController): Flight controller that turns the throttle stick into motor output.
    Returns:
        omega (float): Rotor speed at hover in rad/s.
        throttle (float): Throttle stick at hover between 0 and 1.
    """
    k_thrust = float(model.numeric("rotor_k_thrust").data[0])
    omega_max = float(model.numeric("rotor_omega_max").data[0])
    weight = model.body_subtreemass[model.body(ROOT_BODY).id] * abs(model.opt.gravity[2])
    omega = float(np.sqrt(weight / (4.0 * k_thrust)))
    # The throttle stick goes through the throttle curve and the idle offset of the mixer.
    stick = np.linspace(0.0, 1.0, 1001)
    throttle = (fc.sticks.throttle_command(1000.0 + 1000.0 * stick) - 1000.0) / 1000.0
    output = fc.mixer.output_low + (fc.mixer.output_high - fc.mixer.output_low) * throttle
    return omega, float(np.interp(omega / omega_max, output, stick))
