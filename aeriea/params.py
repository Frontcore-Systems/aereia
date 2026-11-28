"""Constants of the quadcopter and of its tasks."""

# Name of the body the whole vehicle hangs on.
ROOT_BODY = "quadcopter"

# Rotor spin joints in Betaflight order, which is rear right, front right, rear left, and front left
ROTOR_JOINTS = ("propeller_1_spin", "propeller_2_spin", "propeller_3_spin", "propeller_4_spin")

# Actuators in model order, four speed servos and then four thrusts
ACTUATORS = (
    "motor_1", "motor_2", "motor_3", "motor_4",
    "thrust_1", "thrust_2", "thrust_3", "thrust_4",
)

# Speed servos of the four rotors and their thrust actuators
MOTOR_ACTUATORS = ACTUATORS[:4]
THRUST_ACTUATORS = ACTUATORS[4:]

# Distance between two drones that start side by side in one world in m
DRONE_SPACING = 1.0

# Folder names of inference-suite, looked for next to this repo.
MODEL_REPOS = ("inference-suite", "inference_suite", "quadcopter_sim")

# Stick travel per unit of action for roll, pitch, yaw, and throttle
ACTION_SCALE = (0.5, 0.5, 0.5, 0.3)

# Half-widths of the random start for position in m, tilt in rad, speed in m/s, and body rate in rad/s
RESET_NOISE = dict(pos=0.5, tilt=0.3, lin_vel=0.5, ang_vel=1.0)

# Hover starts in the air: the position is drawn evenly from a ball of this radius around the target in m, and the
# velocity from a ball of this radius in m/s, so a start can be on any side and move in any direction. No start is put
# below min_height in m, and the downward speed is limited to what max_brake in m/s^2 can stop above that height.
HOVER_START_BALL = dict(radius=2.0, speed=2.0, min_height=0.1, max_brake=5.0)

# Share of the starts on the floor
GROUND_PROB = 0.2

# Height of a start on the floor in m.
GROUND_Z = 0.02

# Point the hover task holds in m
HOVER_TARGET = (0.0, 0.0, 2.0)

# Weight of each hover reward term. Every term is multiplied by the policy step.
HOVER_REWARD_WEIGHTS = dict(
    position=1.0, position_coarse=0.3, lin_vel=-0.06, ang_vel=-0.02, action_rate=-0.01, termination=-100.0,
)

# Widths of the two position rewards and the distance that ends an episode in m
HOVER_REWARD_PARAMS = dict(position_std=0.5, position_coarse_std=2.0, max_distance=5.0)

# Distance that ends an episode in the replay with floor starts in m. The max_distance of the hover reward must be
# larger than the distance of every start, or training ends that episode in its first step.
GROUND_MAX_DISTANCE = 5.0

# Model arrays copied per world so the randomizer can change them
BATCHED_MODEL_FIELDS = (
    "body_mass", "body_inertia", "body_ipos", "body_subtreemass",
    "actuator_gainprm", "actuator_biasprm", "actuator_gear",
)

# Longest action delay the environment can hold in s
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
    # Chance per policy step that a world draws a new delay
    mixed_chance=0.0,
    # Gusts per second.
    gust_rate=0.2,
    # Time before the first gust of an episode in s
    gust_min_time=0.5,
    # Largest speed a gust adds along each axis in m/s.
    gust_max_velocity=1.0,
)

# Where the Betaflight PID loop runs, numpy on the host or a Warp kernel on the device
FC_BACKENDS = ("numpy", "warp")

# Ranges drawn once when the randomization starts, while the rest are drawn every episode or step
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
