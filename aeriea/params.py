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

# Speed servos of the four rotors, and their thrust actuators.
MOTOR_ACTUATORS = ACTUATORS[:4]
THRUST_ACTUATORS = ACTUATORS[4:]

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

# Model arrays that get one copy per world, so that the randomizer can change them.
BATCHED_MODEL_FIELDS = (
    "body_mass", "body_inertia", "body_ipos", "body_subtreemass",
    "actuator_gainprm", "actuator_biasprm", "actuator_gear",
)

# Longest action delay the environment keeps memory for, in seconds.
MAX_DELAY_LIMIT = 0.05

# Ranges of the domain randomization. A pair is the lowest and the highest value.
RANDOMIZATION = dict(
    # Mass added to the body in kg.
    add_body_mass=(-0.03, 0.06),
    # Shift of the centre of mass of the body along each axis in m.
    add_com_displacement=(-0.01, 0.01),
    # Factor on the inertia of the body.
    inertia_scale=(0.85, 1.15),
    # Factor on the thrust of each rotor.
    thrust_scale=(0.9, 1.1),
    # Factor on the yaw torque the rotors make per unit of thrust.
    yaw_torque_scale=(0.85, 1.15),
    # Factor on the time the rotors take to follow a speed command.
    motor_tau_scale=(0.6, 1.5),
    # Share of the commanded rotor speed the battery can give.
    battery_scale=(0.85, 1.0),
    # Speed of the steady wind of an episode in m/s.
    wind_speed=(0.0, 3.0),
    # Longest delay of an action in seconds.
    max_action_delay=0.02,
    # Chance that a world draws a new delay at every policy step, from 0 to 1.
    mixed_chance=0.0,
    # Gusts per second.
    gust_rate=0.2,
    # Time an episode runs before its first gust, in seconds.
    gust_min_time=0.5,
    # Largest speed a gust adds along each axis in m/s.
    gust_max_velocity=1.0,
)

# Where Betaflight's PID loop runs: numpy on the host, or a Warp kernel on the device of the simulation.
FC_BACKENDS = ("numpy", "warp")

# Ranges that are drawn once per run, when the randomization starts. The others are drawn every episode or step.
STARTUP_RANGES = (
    "add_body_mass", "add_com_displacement", "inertia_scale", "thrust_scale", "yaw_torque_scale", "motor_tau_scale",
)

# Ranges that change nothing, for turning the randomization on one range at a time.
NO_RANDOMIZATION = dict(
    add_body_mass=(0.0, 0.0),
    add_com_displacement=(0.0, 0.0),
    inertia_scale=(1.0, 1.0),
    thrust_scale=(1.0, 1.0),
    yaw_torque_scale=(1.0, 1.0),
    motor_tau_scale=(1.0, 1.0),
    battery_scale=(1.0, 1.0),
    wind_speed=(0.0, 0.0),
    max_action_delay=0.0,
    mixed_chance=0.0,
    gust_rate=0.0,
    gust_min_time=0.0,
    gust_max_velocity=0.0,
)
