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

# Flags of the rotor aerodynamics by the argument of QuadBase, each with what it turns on. All are off by default.
AERO_FLAGS = dict(
    aero_flap="the rotor drag and the blade flapping of RotorPy on every rotor",
    aero_wake="the wake of every rotor as particles, which the rotors of the other drones of its world feel",
    aero_vrs="the vortex ring state model of Johnson, which changes the thrust of a rotor in descent",
    aero_ground="the ground effect of Cheeseman and Bennett with the forward flight form of Leishman",
)

# Air density of the rotor aerodynamics in kg/m³ and the rotor radius in m
AIR_DENSITY = 1.225
ROTOR_RADIUS = 0.0635

# Sites of the rotor hubs in Betaflight order
ROTOR_SITES = ("rotor_1", "rotor_2", "rotor_3", "rotor_4")

# Coefficients of the rotor drag and the blade flapping of RotorPy, for a rotor speed in rad/s and an airspeed in m/s.
# All three are guesses. They are the Hummingbird values of the RotorPy repository, scaled to the 5 inch rotor with
# its thrust constant over its radius, which is 1.563e-6 N s²/rad² over 0.0635 m here.
ROTOR_AERO = dict(
    # Drag in the rotor plane, k_d in N s²/(rad m). A guess from 1.19e-4 of the Hummingbird.
    drag=5.26e-5,
    # Thrust lost with flow along the rotor axis, k_z in N s²/(rad m). A guess from 2.32e-4 of the Hummingbird.
    inflow=1.03e-4,
    # Blade flapping moment, k_flap in N s²/rad. A guess, and RotorPy sets it to zero for both of its vehicles.
    flap=0.0,
    # Thrust lost with flow from above, b_v of Jain in N s³/(m rad²). A guess that keeps the 4.8 % of the thrust
    # per m/s their large quadcopter loses, which their figure 7 implies.
    thrust_decay=7.5e-8,
    # Spread of the thrust noise in a wake, for a wake as fast as the hover induced velocity. Off by default.
    wake_turbulence=0.0,
    # Factor f of Johnson on the inflow the vortex ring state adds.
    vrs_inflow=1.0,
    # Spread of the thrust noise where the vortex ring state adds the most inflow, as a share of the thrust.
    # A guess, since the tests Johnson reviews show peaks from 15 to 80 % of the thrust.
    vrs_fluctuation=0.1,
    # Factor on the thrust the ground adds.
    ground_gain=1.0,
)

# Wake of a rotor as particles. The time between two emissions, the particles of one, and their lifetime are the
# guesses of the task. The spread S and the virtual origin in lengths l are table I of Kiran, Ayanian, and Breuer,
# and l is a guess for this frame, half the mean distance between neighbouring rotors. The merge point in lengths l
# is the one of their page 6, and a jet keeps its half-width of there on the way to it. A particle is left out
# beyond cut half-widths, where it adds less than a thousandth of what it adds at its centre.
WAKE = dict(period=0.01, per_emission=4, lifetime=0.3, spread=0.0667, origin=6.0585, length=0.08, merge=6.5,
            cut=6.0, thrust_clamp=(0.3, 1.2))

# Bounds of the thrust factor of the vortex ring state, the rate of its noise as omega R over the hover induced
# velocity, and the inflow factor kappa of Johnson. All but kappa are guesses.
VRS = dict(thrust_clamp=(0.3, 1.5), noise_rate=1.0, kappa=1.0)

# Ground effect. The rays reach this many rotor radii, the gain fades to nothing over the last one, the height is
# kept above the 0.25 radii of the source, and the thrust ratio is capped, since it has no bound there. The cap is
# a guess.
GROUND = dict(reach=4.0, fade=1.0, lowest=0.25, cap=2.0)

# Points of the vortex ring state model of Johnson, table 4 of TP-2005-213477, with every speed over the hover induced
# velocity. A and B end the baseline curve, D, N, X, and E shape the added inflow, and C and M are in-plane speeds.
VRS_MODEL = dict(z_a=-1.5, z_b=-2.1, x_c=0.75, z_d=-0.2, z_n=-0.45, inflow_n=0.85, z_x=-1.5, inflow_x=1.25, z_e=-2.0,
                 x_m=0.95)

# Grid of the inflow table on the device, as the lowest value, the highest value, and the number of points
VRS_GRID = dict(in_plane=(0.0, 6.0, 241), axial=(-4.0, 0.0, 401))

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
    # Factor on the rotor drag coefficient k_d of each drone, drawn only with aero_flap.
    rotor_drag_scale=(0.5, 1.5),
    # Factor on the inflow coefficient k_z of each drone, drawn only with aero_flap.
    rotor_inflow_scale=(0.5, 1.5),
    # Factor on the flapping coefficient k_flap of each drone, drawn only with aero_flap.
    rotor_flap_scale=(0.5, 1.5),
    # Factors on the thrust lost in a wake and on its thrust noise for each drone, drawn only with aero_wake.
    thrust_decay_scale=(0.5, 1.5),
    wake_turbulence_scale=(0.5, 1.5),
    # Factors on the inflow of the vortex ring state and on its thrust noise for each drone, drawn only with aero_vrs.
    vrs_inflow_scale=(0.5, 1.0),
    vrs_fluctuation_scale=(0.5, 1.5),
    # Factor on the thrust the ground adds for each drone, drawn only with aero_ground.
    ground_gain_scale=(0.5, 1.5),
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
    rotor_drag_scale=(1.0, 1.0),
    rotor_inflow_scale=(1.0, 1.0),
    rotor_flap_scale=(1.0, 1.0),
    thrust_decay_scale=(1.0, 1.0),
    wake_turbulence_scale=(1.0, 1.0),
    vrs_inflow_scale=(1.0, 1.0),
    vrs_fluctuation_scale=(1.0, 1.0),
    ground_gain_scale=(1.0, 1.0),
)
