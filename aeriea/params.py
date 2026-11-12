"""
Constants of the quadcopter and of its tasks.

"""

ROOT_BODY = "quadcopter"

# Betaflight order: 1 rear right, 2 front right, 3 rear left, 4 front left.
ROTOR_JOINTS = ("propeller_1_spin", "propeller_2_spin", "propeller_3_spin", "propeller_4_spin")
ACTUATORS = (
    "motor_1", "motor_2", "motor_3", "motor_4",
    "thrust_1", "thrust_2", "thrust_3", "thrust_4",
)

# Folder names of inference-suite, looked for next to this repo.
MODEL_REPOS = ("inference-suite", "inference_suite", "quadcopter_sim")

# Stick travel per unit of action: roll, pitch, yaw, throttle.
ACTION_SCALE = (0.5, 0.5, 0.5, 0.3)

# Half-widths of the reset noise: m, rad, m/s, rad/s.
RESET_NOISE = dict(pos=0.5, tilt=0.3, lin_vel=0.5, ang_vel=1.0)

# Share of resets on the floor, level and still, at this height (m).
GROUND_PROB = 0.25
GROUND_Z = 0.02

# ---------------------------------------------------------------------------
# Hover. Every weight carries its sign; every term is multiplied by dt.
# ---------------------------------------------------------------------------

HOVER_TARGET = (0.0, 0.0, 2.0)

HOVER_REWARD_WEIGHTS = dict(
    position=1.0, position_coarse=0.5, lin_vel=-0.02, ang_vel=-0.02, action_rate=-0.01, termination=-100.0,
)

# position = exp(-(err / std)^2); coarse pulls from the floor; farther than max_distance ends it.
HOVER_REWARD_PARAMS = dict(position_std=0.5, position_coarse_std=2.0, max_distance=3.0)
