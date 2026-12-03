# Aeriea's Physics Background

## Introduction

Ever since I was a kid, I actually like planes a lot. Growing up not having too much every plane flights felt so precious and memorable. It motivated me to study hard to be an aerospace engineer once, but then a string of events turned me into a roboticist that... does aerial robotics.

Which is great honestly. I started off working in robot learning for legged locomotion. I have been long-fascinated with quite a lot of agile flight robot learning, but it seems that I have not found stacks that could suit my needs until I read that [MuJoCo supports fluid dynamics by some clever tricks like what they did with the contact dynamics](https://mujoco.readthedocs.io/en/stable/computation/fluid.html) \[1\]. The more I delve into it, the more I think “alright, this is sick” and got me thinking that maybe I should write my own simulator.

Aeriea started as a curiosity on how far I could stress-test MuJoCo for aerial sim. Then it became more: I added perception and control stacks, and suddenly it became an agile flight suite. I have recently split up the suite and the simulator, in which I name the suite Nimble. It will come public soon!

With that in mind, I think I have to talk more on the derivation of the physics behind Aeriea. Any suggestions to improve the project are more than welcome!

## Fundamentals

A fluid can be described as a continuous, smooth medium that has, at every point in space and time,

- a density $\rho$, the mass per volume in kg/m$^3$,

- a velocity $\mathbf u$, the speed and direction the fluid moves with in m/s.

Air at the speeds of a drone barely compresses, so we keep $\rho$ constant everywhere. What is left to describe is how the velocity changes when a rotor or a wall is in the way.

### Momentum and thrust

A rotor makes thrust by pushing air down. By Newton’s second law, the force on the air equals the momentum it gains per second. Air of density $\rho$ that flows with speed $u$ through an area $A$ carries the momentum flux

$$
\dot{\mathbf p} = \rho \, A \, u \, \mathbf u  \tag{1}
$$

where $\rho A u$ is the mass per second through the area and $\mathbf u$ the velocity each kilogram carries. The thrust on the rotor is the same force in the other direction, by Newton’s third law.

### Momentum theory

Momentum theory treats the rotor as a thin disc of area $A = \pi R_r^2$ that adds a pressure jump to the air through it. In hover, the air reaches the disc at the induced velocity $v_h$ and leaves far below at $2 v_h$. Conservation of mass, momentum, and energy along the stream then gives

$$
T = 2 \rho A v_h^2, \qquad v_h = \sqrt{\frac{T}{2 \rho A}}  \tag{2}
$$

where $T$ is the thrust and $v_h$ the hover induced velocity. When the rotor also moves through the air with speed $V$, Glauert’s form keeps the same mass flow argument with the total speed of the air at the disc:

$$
T = 2 \rho A v_i \sqrt{V^2 + v_i^2}  \tag{3}
$$

where $v_i$ is the induced velocity in that flight. In descent the flow through the disc can go both ways, and there momentum theory breaks down.

### Blade element

A blade is a wing that moves in a circle. The lift of a wing section grows with the angle $\alpha$ at which the air meets it, as long as it does not stall. That angle is set by the pitch of the blade and by the air coming through the disc: air coming up raises $\alpha$, air going down with the induced flow or another wake lowers it. So with a fixed pitch, any flow along the axis changes the thrust, which is why several terms below write thrust as a function of the inflow.

### Dimensionless numbers

Rotors of different sizes are compared through two ratios to the tip speed $\Omega R_r$, with $\Omega$ the rotor speed in rad/s:

$$
C_T = \frac{T}{\rho A (\Omega R_r)^2}, \qquad \mu = \frac{V_{\parallel}}{\Omega R_r}  \tag{4}
$$

where $C_T$ is the thrust coefficient and $\mu$ the advance ratio, with $V_{\parallel}$ the airspeed in the rotor plane. Note that some authors put a factor 2 in $C_T$.

### Jets

The air pushed down by a rotor forms a jet that mixes with the still air around it. Far enough downstream, a turbulent jet forgets the details of where it came from and keeps one shape, only scaled: its half-width $r$, where the speed is half the centreline speed, grows linearly with the distance, and its centreline speed drops inversely with it. The point the jet seems to grow from is its virtual origin. This self-similarity is what lets us describe a whole wake with a few constants.

## Rotor law

A rotor cannot change its speed instantly: the motor and the inertia of the blades lag behind the command, and the thrust grows with the square of the speed, since both the mass of air the blades push and the speed they push it with grow with the rotor speed. Every motor $m$ receives a command $c_m$ between 0 and 1. The kernel `write_controls` in `aeriea/rotors.py` turns it into the two controls of the model:

$$
u_m = \omega_{max} \, c_m, \qquad T_m = k_{thrust} \, \omega_m^2, \qquad \omega_m = \max(s_m \dot q_m, 0)  \tag{5}
$$

where $u_m$ is the setpoint of the velocity servo of the rotor, $T_m$ is the thrust of the rotor, $\omega_m$ is its speed, $\dot q_m$ is the speed of the rotor joint, and $s_m$ is the spin direction, $+1$ for counter-clockwise seen from above. The speed is clipped at zero, since a fixed-pitch rotor spinning backwards gives no useful thrust. The servo follows $u_m$ with the time constant `rotor_tau` of 33 ms. The constants are read from the model:

- $k_{thrust}$ (`rotor_k_thrust`), thrust constant of the rotor in N s$^2$/rad$^2$,

- $\omega_{max}$ (`rotor_omega_max`), top rotor speed in rad/s.

The same law is also written in `Rotors.control`, `RotorModel`, and `RotorModelWarp`, and the three give the same controls up to float32 rounding.

## Airspeed at a rotor

A rotor does not care how fast the drone moves over the ground, only how fast the air moves through it. A rotor away from the centre also moves when the drone turns, so the rotors of one drone see different air. Every term below therefore needs the air seen by rotor $i$ in the body frame. It reads

$$
\mathbf v_{a,i} = R^\top \mathbf v + \boldsymbol\omega \times \mathbf r_i - R^\top \mathbf w  \tag{6}
$$

where $R$ is the attitude of the drone, $\mathbf v$ is its velocity in the world frame, $\boldsymbol\omega$ is its body rate, $\mathbf r_i$ is the position of hub $i$ in the body frame, and $\mathbf w$ is the wind of the world. Some terms also add $\mathbf w_i$, the wind that the wakes of other drones bring to rotor $i$.

Whether a flow is strong or weak depends on how hard the rotor itself pushes air. A descent of 2 m/s is nothing to a rotor at full throttle, but a lot to one at idle. So several terms measure the flow in units of the hover induced velocity, the speed at which a hovering rotor pushes air through its disc,

$$
v_h = \sqrt{\frac{T}{2 \rho A}} = \omega \sqrt{\frac{k_{thrust}}{2 \rho A}}, \qquad A = \pi R_r^2  \tag{7}
$$

where $T$ is the thrust, $A$ is the disc area, $\rho$ (`AIR_DENSITY`) is the air density in kg/m$^3$, and $R_r$ (`ROTOR_RADIUS`) is the rotor radius in m.

## Rotor drag and blade flapping

The drag and flapping terms (flag `flap`, kernel `rotor_drag_flap` in `aeriea/rotor_aero.py`) follow RotorPy \[2\]. A rotor moving edgewise has one blade advancing into the air and the other retreating, so the advancing blade makes more lift. The disc tilts back, which pulls the drone against its motion and twists it. Both grow with the rotor speed and the airspeed. The drag of rotor $i$ reads

$$
\mathbf D_i = -K \eta_i \mathbf v_{a,i}, \qquad K = \mathop{\mathrm{diag}}(k_d, k_d, k_z)  \tag{8}
$$

and its flapping moment reads

$$
\mathbf m_i = -k_{flap} \, \eta_i \, \mathbf v_{a,i} \times \mathbf b_3  \tag{9}
$$

where $\eta_i$ is the speed of rotor $i$ in rad/s, $\mathbf b_3$ is the rotor axis, and $\mathbf v_{a,i}$ is the airspeed of the hub in m/s. The drag acts at the hub, and the forces and moments of all rotors are summed. RotorPy leaves $\mathbf v_{a,i}$ undefined, so here it is the velocity of the hub minus the wind there, in the body frame, wakes included: both terms read $\mathbf v_{a,i} - R^\top \mathbf w_i$. The thrust $k_\eta \eta^2$ of RotorPy is our $k_{thrust} \omega^2$.

The $k_z$ entry is the thrust lost to flow along the axis: air coming down through the disc, as in a climb, lowers the angle at which it meets the blades, so they lift less. When the wake or the vortex ring state term already computes that thrust, it is left out here: with the wake on, the axial airspeed leaves out $\mathbf w_i$, and with the vortex ring state on, a descent counts as no axial airspeed.

The coefficients are the Hummingbird values of the RotorPy repository, scaled to our 5 inch rotor by the thrust constant over the radius ($1.563 \times 10^{-6}$ N s$^2$/rad$^2$ over 0.0635 m):

- $k_d$ (`drag`), drag in the rotor plane in N s$^2$/rad/m, scaled from $1.19 \times 10^{-4}$ of the Hummingbird,

- $k_z$ (`inflow`), thrust lost with flow along the rotor axis in N s$^2$/rad/m, scaled from $2.32 \times 10^{-4}$ of the Hummingbird,

- $k_{flap}$ (`flap`), blade flapping moment in N s$^2$/rad, set to zero, as RotorPy does for both its vehicles.

All three live in `ROTOR_AERO`.

## Thrust

The kernel `rotor_thrust` in `aeriea/rotor_aero.py` writes the thrust of every rotor as the rotor law times one factor per term that is on:

$$
T = k_{thrust} \, \omega^2 \, F_{wake} \, F_{vrs} \, F_{ground}  \tag{10}
$$

Each effect below changes the thrust by some share, and they come from different causes, so we multiply them. Here $F_{wake}$, $F_{vrs}$, and $F_{ground}$ are the factors of the wake, the vortex ring state, and the ground effect. Below 1 rad/s a rotor has no hover induced velocity to scale the flow with, so all three factors stay at one.

### Wake

A rotor under another drone flies in air already pushed down. That air meets the blades at a smaller angle, so they lift less, and since a wake is turbulent, the thrust also shakes. For the thrust lost in the wake of another drone (flag `wake`), we take the model of Jain et al. \[3\], where the thrust drops by $b_v v_{on} \omega^2$ in an oncoming flow $v_{on}$ from above. The factor reads

$$
F_{wake} = \mathop{\mathrm{clip}}\left(1 - \frac{b_v v_{on}}{k_{thrust}} + \sigma_w \min\left(\frac{|R^\top \mathbf w_i|}{v_h}, 1\right) n, \; F_{low}, \; F_{high}\right)  \tag{11}
$$

where $v_{on}$ is the wind of the other wakes along the rotor axis in m/s, $n$ is a standard normal draw for each rotor and step, and the constants are

- $b_v$ (`ROTOR_AERO["thrust_decay"]`), thrust lost with flow from above in N s$^3$/(m rad$^2$), set to $0.048 \, k_{thrust} = 7.5 \times 10^{-8}$, so the rotor loses the 4.8 % of thrust per m/s that the large quadcopter of \[3\] loses,

- $\sigma_w$ (`ROTOR_AERO["wake_turbulence"]`), spread of the thrust noise in a wake as fast as the hover induced velocity, off by default,

The bounds of the factor are a guess by experimentation:

- $F_{low}$, $F_{high}$ (`WAKE["thrust_clamp"]`), bounds of the factor, 0.3 and 1.2.

### Vortex ring state

When a rotor descends at about its own induced velocity, it sinks into the air it has just pushed down. The air recirculates around the tips into a ring, the thrust drops and shakes, and momentum theory has no solution there. So for the vortex ring state (flag `vrs`), we take the empirical inflow model of Johnson \[4\]. The induced velocity reads

$$
v = \kappa \left(v_{base} + f \, \Delta v\right)  \tag{12}
$$

where $v_{base}$ is the baseline inflow, $\Delta v$ is the inflow the vortex ring state adds, both read from a table over the in-plane speed $V_x$ and the axial speed $V_z$ (positive in climb) in units of $v_h$, and $\kappa$ and $f$ are factors given below. The thrust coefficient of \[4\] is ours, $C_T = T / (\rho A (\Omega R)^2)$.

Johnson gives no thrust for a fixed-pitch rotor, so we let the thrust follow the inflow through the disc linearly, as his blade element relation does:

$$
\frac{T}{T_0} = 1 - s \left( (V_z + v) - (V_z + v)_{level} \right), \qquad s = \frac{2 k_z}{\sqrt{2 \rho A k_{thrust}}}  \tag{13}
$$

where $T_0$ is the thrust out of the vortex ring state and $(V_z + v)_{level}$ is the inflow in level flight. The slope $s$ is our choice, made so that it meets the $k_z$ term of RotorPy at hover. In a descent, $V_z < 0$, the factor reads

$$
F_{vrs} = \mathop{\mathrm{clip}}\left(\frac{T}{T_0} + \sigma_v \frac{f \Delta v}{\Delta v_{peak}} n_v, \; F_{low}, \; F_{high}\right), \qquad \Delta v_{peak} = \lambda_X - (z_{X,0} + 2)  \tag{14}
$$

The noise grows with the added inflow, since the recirculation is what makes the thrust shake. Here $\Delta v_{peak}$ is the inflow the model adds at point X in axial flow (momentum theory gives 2 there), and $n_v$ is a noise that every rotor keeps in every state, so it is already running when the rotor enters the vortex ring. It changes on the time air needs to cross the rotor, $R_r / v_h$, so a rotor pushing harder shakes faster:

$$
n_v \leftarrow k \, n_v + \sqrt{1 - k^2} \, \xi, \qquad k = \max\left(1 - r_n \frac{v_h}{R_r} \Delta t, 0\right)  \tag{15}
$$

with $\xi$ a standard normal draw and $\Delta t$ the physics step. The constants are

- $\kappa$ (`VRS["kappa"]`), inflow factor, from \[4\],

- $f$ (`ROTOR_AERO["vrs_inflow"]`), factor on the inflow the vortex ring state adds, from \[4\],

- $\sigma_v$ (`ROTOR_AERO["vrs_fluctuation"]`), spread of the thrust noise where the added inflow peaks, as a share of the thrust, set to 0.1. The tests reviewed in \[4\] show peaks from 15 to 80 % of the thrust, and a normal noise with a spread of 0.1 reaches 15 to 20 % at 1.5 to 2 spreads, so this sits at the low end of that range.

These are the two variables where I had to make a guess by sheer experimentation:

- $r_n$ (`VRS["noise_rate"]`), rate of the noise in units of $v_h / R_r$, set to 1, so the noise changes once per time the air needs to cross a rotor radius, about 9 ms in hover,

- $F_{low}$, $F_{high}$ (`VRS["thrust_clamp"]`), bounds of the factor, 0.3 and 1.5.

#### Inflow of the model

`aeriea/vrs_inflow.py` computes $v_{base}$ and $\Delta v$ on the host with the algorithm of \[4\]. The last segment ends at point E, and the values at N and X are those of axial flow. Every speed is in units of $v_h$, with $z = V_z / v_h$ and $x = V_x / v_h$.

Momentum theory in forward flight gives

$$
v = \frac{1}{\sqrt{x^2 + (z + v)^2}}  \tag{16}
$$

Squaring it gives $v^4 + 2 z v^3 + (x^2 + z^2) v^2 - 1 = 0$, which `momentum` solves through its companion matrix, taking the largest or the smallest positive root. Its slope in $z$ comes from implicit differentiation:

$$
\frac{dv}{dz} = -\frac{v (z + v)}{x^2 + (z + v)^2 + v (z + v)}  \tag{17}
$$

##### Baseline.

Between descent rates of about $-2$ and $0$, momentum theory gives no physical root, since there the air through the disc would have to go both ways. The baseline bridges that gap. Forward speed blows the wake away from the disc, so the gap shrinks as $x$ grows. Above $z = 0$ or beyond $x = x_C$, the baseline is momentum theory, on its upper root for $z > -1.9$. Below that, the ends of the baseline move with the in-plane speed:

$$
z_A = z_{A,0} + 0.2 \left(\frac{x}{x_C}\right)^2, \qquad z_B = z_{B,0} + 0.2 \left(\frac{x}{x_C}\right)^2  \tag{18}
$$

and for $x / x_C > 0.5$ also $z_B \leftarrow z_B + 0.7 (z_A - z_B) (2 x / x_C - 1)^3$, where $z_{A,0}$ and $z_{B,0}$ are the ends in axial flow. Between $z_B$ and $z_A$ the baseline is the cubic $b z + c z^2 + d z^3$ that meets the upper root at $z_A$ in value and slope, and the lower root at $z_B$ in value. Outside, it is the upper root at or above $z_A$ and the lower root at or below $z_B$.

##### Added inflow.

On top of the baseline, the ring adds inflow, peaking between N and X. Where the total inflow is level, a faster descent no longer moves more air through the disc, which is the stability boundary. $\Delta v$ is zero in climb and beyond $x = x_M$. Below, with $\ell = 1 - (x / x_M)^2$, the points move as

$$
z_N = \tfrac12 (z_{N,0} + z_{X,0}) + \tfrac12 (z_{N,0} - z_{X,0}) \, \ell^{0.2}, \qquad z_X = \tfrac12 (z_{N,0} + z_{X,0}) - \tfrac12 (z_{N,0} - z_{X,0}) \, \ell^{1.5}  \tag{19}
$$

$$
z_D = z_{D,0}, \qquad z_E = z_{E,0} + (z_X - z_{X,0})  \tag{20}
$$

At N and X, the model lifts the inflow of axial momentum theory to its own values $\lambda_N$ and $\lambda_X$, faded out towards M:

$$
\Delta_N = \left(\lambda_N - (z_{N,0} + v_{mom}(z_{N,0}, 0))\right) \sqrt{1 - (x / x_M)^6}  \tag{21}
$$

where $v_{mom}$ is the momentum theory inflow, and likewise for $\Delta_X$. The total inflow $z + v_{base} + \Delta v$ is level at N and X, the stability boundary, so the slope of $\Delta v$ there is $-(1 + dv/dz)$ of momentum theory. Between $z_E$ and $z_D$, three cubics in $z$ meet these conditions, and $\Delta v$ is zero outside:

- for $z_N \le z < z_D$, $\Delta v = 0$ and level at $z_D$, with value $\Delta_N$ and the slope at $z_N$,

- for $z_X \le z < z_N$, value $\Delta_N$ and the slope at $z_N$, value $\Delta_X$ and the slope at $z_X$,

- for $z_E < z < z_X$, no constant term, value $\Delta_X$ and the slope at $z_X$, and $\Delta v = 0$ at $z_E$.

`inflow_table` tabulates $v_{base}$ and $\Delta v$ on the grid `VRS_GRID` for the lookup on the device. The grid is given as the lowest value, the highest value, and the number of points of the in-plane and the axial speed. The points live in `VRS_MODEL`, all taken from \[4\] in units of $v_h$:

- $z_{A,0}$, $z_{B,0}$ (`z_a`, `z_b`), ends of the baseline cubic,

- $z_{D,0}$, $z_{N,0}$, $z_{X,0}$, $z_{E,0}$ (`z_d`, `z_n`, `z_x`, `z_e`), points that shape the added inflow,

- $\lambda_N$, $\lambda_X$ (`inflow_n`, `inflow_x`), inflow of the model at N and X,

- $x_C$, $x_M$ (`x_c`, `x_m`), in-plane speeds where the baseline and the added inflow end.

### Ground effect

Near the floor, the air pushed down cannot spread freely, so the rotor needs less induced velocity for the same thrust: at the same speed it lifts more. Forward speed blows the wake behind the rotor before it hits the floor, which weakens the effect. To simulate ground effect (flag `ground`), we take the model of Cheeseman and Bennett with the forward flight form of Leishman, as given by Newman \[5\]. The equation reads

$$
\frac{T_{IGE}}{T_{OGE}} = \frac{1}{1 - \left(\dfrac{\cos\chi}{4 Z / R_r}\right)^2}, \qquad \cos\chi = \frac{2}{C_T} \left( \sqrt{\mu^4 + \frac{C_T^2}{4}} - \mu^2 \right), \qquad \mu = \frac{\sqrt{v_{a,x}^2 + v_{a,y}^2}}{\omega R_r}  \tag{22}
$$

where $T_{IGE}$ and $T_{OGE}$ are the thrust in and out of ground effect, $Z$ is the distance from the hub to the floor along the rotor axis, $\chi$ is the wake angle, $\mu$ is the advance ratio from the in-plane airspeed of the world wind alone, and $C_T$ is the thrust coefficient of \[5\], which is twice ours: $2 T / (\rho A (\Omega R)^2) = 2 k_{thrust} / (\rho \pi R_r^4)$. The source keeps $Z / R_r$ above 0.25.

$Z$ comes from one ray per rotor in `aeriea/ground_rays.py`, cast at the geoms of group 0, which holds the floor and no part of a drone, so a drone never feels ground effect from itself. Since the ratio has no bound near the floor, we cap it. We also fade the gain out at the end of the rays, so the thrust does not jump when the floor comes into reach:

$$
\frac{T_{IGE}}{T_{OGE}} = \frac{1}{\max\left(1 - \left(\dfrac{\cos\chi}{4 \max(Z / R_r, \; Z_{low})}\right)^2, \; 1 / c\right)}  \tag{23}
$$

$$
F_{ground} = 1 + g \left( \frac{T_{IGE}}{T_{OGE}} - 1 \right) \min\left(\frac{Z_{reach} - Z / R_r}{Z_{fade}}, 1\right) \quad \text{for} \quad 0 \le Z / R_r < Z_{reach}  \tag{24}
$$

where

- $Z_{reach}$ (`GROUND["reach"]`), reach of the rays in rotor radii,

- $Z_{fade}$ (`GROUND["fade"]`), length over which the gain fades, in rotor radii,

- $Z_{low}$ (`GROUND["lowest"]`), lowest height in rotor radii, 0.25 from \[5\],

- $c$ (`GROUND["cap"]`), cap of the thrust ratio, set to 2. In hover the cap only acts below $Z / R_r = 1/(4\sqrt{0.5}) \approx 0.35$, about 2 cm from hub to floor, which is a drone that has already landed,

- $g$ (`ROTOR_AERO["ground_gain"]`), factor on the thrust the ground adds.

## Wake of the rotors

For the wake (flag `wake`, `aeriea/rotor_wake.py`), we follow Kiran, Ayanian, and Breuer \[6\]. A wake is air that has left the rotor and drifts on its own. It stays where it was shed while the drone flies away, and it slows and widens as it mixes. So we model it with particles: every rotor sheds them, and the rotors of other drones in the same world feel them as the wind $\mathbf w_i$.

### Emission

In \[6\], the downwash is a jet along the vehicle axis in still air, scaled by the induced velocity, and the jet takes no share of the vehicle velocity. So a particle starts at the hub with the jet velocity alone, in the world frame, and stays behind as the rotor flies on. The jet starts with $g_j v_i$ down the rotor axis. The hover value $v_h$ alone would be wrong in fast flight, where the rotor meets fresh air and pushes it less, so $v_i$ solves the Glauert relation

$$
v_i = \frac{v_h^2}{\sqrt{V^2 + v_i^2}}  \tag{25}
$$

in closed form:

$$
v_i^2 = \tfrac12 \left( \sqrt{V^4 + 4 v_h^4} - V^2 \right)  \tag{26}
$$

where $v_h = \sqrt{T / (2 \rho A)}$ is taken from the current thrust and $V$ is the airspeed of the hub. A stopped rotor, like the one of a parked drone, has no wake.

### Start speed of the jet

The wake has to carry the momentum the rotor gave the air, otherwise it would push the drones below too hard or too soft. A jet with the profile of \[6\],

$$
u = \frac{u_0}{\left(1 + (\sqrt2 - 1) \xi^2\right)^2}  \tag{27}
$$

where $u_0$ is the centreline velocity and $\xi$ the distance from the axis over the half-width $r$, carries the momentum flux $\rho \pi u_0^2 r^2 / (3 (\sqrt2 - 1))$. Setting it equal to the thrust of a hovering rotor, $T = 2 \rho A v_i^2$, gives

$$
u_0 = v_i \frac{R_r}{r} \sqrt{6 (\sqrt2 - 1)} = g_j \, v_i  \tag{28}
$$

with $r$ the half-width at the rotor. That is $g_j = 1.49$ here, where the measurements of \[6\] show a peak of about 1.0 and the far wake of momentum theory has 2. A rotor in flight keeps the factor on its own $v_i$, which is our choice.

### Wind of the wakes

A particle slows with the distance $s$ it has travelled, as the centreline of a turbulent jet does:

$$
u = \frac{u_0 \, a}{s + a}  \tag{29}
$$

where $a$ is the distance to the virtual origin. Integrating $\dot s = u$ over the age $t$ of the particle gives

$$
(s + a)^2 = a^2 + 2 u_0 a t  \tag{30}
$$

The half-width grows as $r = S (s + a)$, with $S$ the spread, which holds only beyond the merge point $z_m$. Before it, the measured half-width stays about the same, so we hold it at its value there:

$$
r = S \left( \max(s, z_m) + a \right)  \tag{31}
$$

Across a steady jet, the particles should add up to the profile above. For that, each particle is felt with the same bracket to the power $-5/2$, times its share of the length of the jet. The particles of one emission lie $u \, \Delta t_p$ apart, and the share carries the factor $3 \sqrt{\sqrt2 - 1} / 4 = 0.4827$:

$$
\mathbf w_i \mathrel{+}= \frac{0.4827 \, u \, \Delta t_p}{r \left(1 + (\sqrt2 - 1) \xi^2\right)^{5/2}} \, \frac{a}{s + a} \, \mathbf u_0  \tag{32}
$$

where $\Delta t_p$ is the time between two emissions and $\mathbf u_0$ is the start velocity of the particle. The paper fits one merged jet per vehicle; here every rotor sheds its own particles and their winds add, which is our choice. Both kernels run once every emission period. The constants live in `WAKE`:

- $\Delta t_p$ (`period`), time between two emissions in s, set to 0.01. It is a third of the 33 ms time constant of the rotor, so the wake follows every change of thrust the rotor can make,

- (`per_emission`), particles of one emission, set to 4. They lie evenly along the way of one period, so in hover, with $u_0 \approx 10$ m/s, they are about 2.6 cm apart, against a half-width of about 6.7 cm at the rotor. Neighbouring particles overlap, and their sum looks like a smooth jet,

- (`lifetime`), lifetime of a particle in s, set to 0.3. In hover a particle travels about 1.3 m in that time and slows to about 2.8 m/s, a quarter of its start speed. A drone further below than that is left without a wake,

- $S$ (`spread`), spread of the jet, from \[6\],

- $a / l$ (`origin`), virtual origin in lengths $l$, from \[6\],

- $l$ (`length`), reference length in m, set to 0.08, half the mean distance between neighbouring rotors of this frame, since \[6\] scales its jet by the size of the vehicle and our frame is not theirs,

- $z_m / l$ (`merge`), merge point in lengths $l$, from \[6\],

- (`cut`), half-widths beyond which a particle is left out, set to 6, since $(1 + (\sqrt2 - 1) \, 6^2)^{-5/2} \approx 10^{-3}$ of its centre value,

- $F_{low}$, $F_{high}$ (`thrust_clamp`), bounds of $F_{wake}$.

## References

1.  MuJoCo Documentation, “Fluid forces,” <https://mujoco.readthedocs.io/en/stable/computation/fluid.html>.

2.  S. Folk, J. Paulos, and V. Kumar, “RotorPy: A Python-based multirotor simulator with aerodynamics for education and research,” arXiv:2306.04485, 2023.

3.  K. P. Jain, T. Fortmuller, J. Byun, S. A. Mäkiharju, and M. W. Mueller, “Modeling of aerodynamic disturbances for proximity flight of multirotors,” in *International Conference on Unmanned Aircraft Systems (ICUAS)*, 2019.

4.  W. Johnson, “Model for vortex ring state influence on rotorcraft flight dynamics,” NASA Technical Paper TP-2005-213477, 2005.

5.  S. J. Newman, “Modelling ground effect (Cheeseman & Bennett + Leishman),” Technical Report AFM-11/17, Aerodynamics and Flight Mechanics Research Group, University of Southampton, 2011.

6.  A. Kiran, N. Ayanian, and K. Breuer, “Influence of static and dynamic downwash interactions on multi-quadrotor systems,” arXiv:2507.09463, 2025.
