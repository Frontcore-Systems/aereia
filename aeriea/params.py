"""Constants of the quadcopter and of its tasks."""

# Name of the body the whole vehicle hangs on.
ROOT_BODY = "quadcopter"

# Spin joints of the rotors in Betaflight order: rear right, front right, rear left, front left.
ROTOR_JOINTS = ("propeller_1_spin", "propeller_2_spin", "propeller_3_spin", "propeller_4_spin")

# Actuators of the model, in model order: four speed servos, then four thrusts.
ACTUATORS = (
    "motor_1", "motor_2", "motor_3", "motor_4",
    "thrust_1", "thrust_2", "thrust_3", "thrust_4",
)

# Folder names of inference-suite, looked for next to this repo.
MODEL_REPOS = ("inference-suite", "inference_suite", "quadcopter_sim")

# Stick travel per unit of action for roll, pitch, yaw and throttle.
ACTION_SCALE = (0.5, 0.5, 0.5, 0.3)

# Half-width of the random start: position in m, tilt in rad, speed in m/s and body rate in rad/s.
RESET_NOISE = dict(pos=0.5, tilt=0.3, lin_vel=0.5, ang_vel=1.0)

# Share of the starts that are on the floor, from 0 to 1.
GROUND_PROB = 0.0

# Height of a start on the floor in m.
GROUND_Z = 0.02

# Point the hover task holds, in m.
HOVER_TARGET = (0.0, 0.0, 2.0)

# Weight of each hover reward term. Every term is multiplied by the policy step.
HOVER_REWARD_WEIGHTS = dict(
    position=1.0, position_coarse=0.0, lin_vel=-0.02, ang_vel=-0.02, action_rate=-0.01, termination=-100.0,
)

# Widths of the two position rewards and the distance that ends an episode, all in m.
HOVER_REWARD_PARAMS = dict(position_std=0.5, position_coarse_std=2.0, max_distance=1.5)

# Distance that ends an episode with floor starts in m, wider because the target is 2 m away.
GROUND_MAX_DISTANCE = 3.0
