"""Constants of the quadcopter physics."""

# Name of the body the whole vehicle hangs on.
ROOT_BODY = "quadcopter"

# Rotor spin joints in Betaflight order
ROTOR_JOINTS = ("propeller_1_spin", "propeller_2_spin", "propeller_3_spin", "propeller_4_spin")

# Actuators in model order with four speed servos and then four thrusts
ACTUATORS = (
    "motor_1", "motor_2", "motor_3", "motor_4",
    "thrust_1", "thrust_2", "thrust_3", "thrust_4",
)

# What each flag of the rotor aerodynamics turns on
AERO_FLAGS = dict(
    aero_flap="the rotor drag and the blade flapping of RotorPy on every rotor",
    aero_wake="the wake of every rotor as particles, which the rotors of the other drones of its world feel",
    aero_vrs="the vortex ring state model of Johnson, which changes the thrust of a rotor in descent",
    aero_ground="the ground effect of Cheeseman and Bennett with the forward flight form of Leishman",
)

# Air density in kg/m³
AIR_DENSITY = 1.225

# Rotor radius in m
ROTOR_RADIUS = 0.0635

# Sites of the rotor hubs in Betaflight order
ROTOR_SITES = ("rotor_1", "rotor_2", "rotor_3", "rotor_4")

# Coefficients of the rotor aerodynamics with their sources in docs/physics.md
ROTOR_AERO = dict(
    # Drag in the rotor plane k_d in N s²/rad/m
    drag=5.26e-5,
    # Thrust lost with flow along the rotor axis k_z in N s²/rad/m
    inflow=1.03e-4,
    # Blade flapping moment k_flap in N s²/rad
    flap=0.0,
    # Thrust lost with flow from above b_v in N s³/m/rad²
    thrust_decay=7.5e-8,
    # Spread of the thrust noise in a wake as fast as the hover induced velocity
    wake_turbulence=0.0,
    # Factor f of Johnson on the inflow the vortex ring state adds
    vrs_inflow=1.0,
    # Spread of the thrust noise as a share of thrust where the vortex ring state adds the most inflow
    vrs_fluctuation=0.1,
    # Factor on the thrust the ground adds
    ground_gain=1.0,
)

# Wake of a rotor as particles with its sources in docs/physics.md
WAKE = dict(period=0.01, per_emission=4, lifetime=0.3, spread=0.0667, origin=6.0585, length=0.08, merge=6.5,
            cut=6.0, thrust_clamp=(0.3, 1.2))

# Thrust factor bounds and noise rate and inflow factor of the vortex ring state
VRS = dict(thrust_clamp=(0.3, 1.5), noise_rate=1.0, kappa=1.0)

# Reach and fade and lowest height in rotor radii and the thrust ratio cap of the ground effect
GROUND = dict(reach=4.0, fade=1.0, lowest=0.25, cap=2.0)

# Points of table 4 of Johnson with every speed over the hover induced velocity
VRS_MODEL = dict(z_a=-1.5, z_b=-2.1, x_c=0.75, z_d=-0.2, z_n=-0.45, inflow_n=0.85, z_x=-1.5, inflow_x=1.25, z_e=-2.0,
                 x_m=0.95)

# Lowest value and highest value and number of points of each axis of the inflow table
VRS_GRID = dict(in_plane=(0.0, 6.0, 241), axial=(-4.0, 0.0, 401))

# Speed servos of the four rotors and their thrust actuators
MOTOR_ACTUATORS = ACTUATORS[:4]
THRUST_ACTUATORS = ACTUATORS[4:]

# Folders next to this repo that may hold the scene file
MODEL_REPOS = ("inference-suite", "inference_suite", "quadcopter_sim")
