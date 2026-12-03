# Physics of aeriea

Every term of the physics, the equations it runs, and where each one comes from. Speeds are in m/s, rotor speeds in rad/s, forces in N, and lengths in m unless a section says otherwise. The constants live in `aeriea/params.py` under the names given here.

## Rotor law

The kernel `write_controls` in `aeriea/rotors.py` turns the command $c_m$ of motor $m$, between 0 and 1, into the two controls of the model:

$$u_m = \omega_{max} \, c_m, \qquad T_m = k_{thrust} \, \omega_m^2, \qquad \omega_m = \max(s_m \dot q_m, 0)$$

$u_m$ is the setpoint of a velocity servo with the time constant `rotor_tau` of 33 ms, $\dot q_m$ the speed of the rotor joint, and $s_m$ its spin direction, plus one for counter-clockwise from above. $k_{thrust}$ and $\omega_{max}$ come from the numeric elements `rotor_k_thrust` and `rotor_omega_max` of the model. For commands between 0 and 1, the three copies of the law in `Rotors.control`, `RotorModel`, and `RotorModelWarp` give the same controls to float32 rounding.

## Airspeed at a rotor

Every term below reads the air at rotor $i$ in the body frame, from the velocity $\mathbf v$ and the body rates $\boldsymbol\omega$ of the drone, the hub place $\mathbf r_i$, and the wind $\mathbf w$ of the world:

$$\mathbf v_{a,i} = R^\top \mathbf v + \boldsymbol\omega \times \mathbf r_i - R^\top \mathbf w$$

$R$ is the attitude of the drone. The wind $\mathbf w_i$ the wakes of other drones add at the rotor comes on top where a term says so. The hover induced velocity of a rotor at speed $\omega$ is

$$v_h = \sqrt{\frac{T}{2 \rho A}} = \omega \sqrt{\frac{k_{thrust}}{2 \rho A}}, \qquad A = \pi R_r^2$$

with the air density $\rho$ = `AIR_DENSITY` and the rotor radius $R_r$ = `ROTOR_RADIUS`.

## Rotor drag and blade flapping

Flag `flap`, kernel `rotor_drag_flap` in `aeriea/rotor_aero.py`. The source is RotorPy, 2306.04485v1.pdf, page 2.

Equation 8 is the rotor drag

$$\mathbf D_i = -K \eta_i \mathbf v_{a,i}, \qquad K = \mathrm{diag}(k_d, k_d, k_z)$$

and equation 9 is the flapping moment

$$\mathbf m_i = -k_{flap} \, \eta_i \, \mathbf v_{a,i} \times \mathbf b_3$$

The sums $\mathbf f_a$ and $\mathbf m_a$ close section II-B, with the drag acting at the rotor hub. The paper leaves $\mathbf v_{a,i}$ undefined, so it is the velocity of hub $i$ less the wind there, in the body frame. Here that wind holds the wakes too, so the drag and the moment read $\mathbf v_{a,i} - R^\top \mathbf w_i$. Its thrust $k_\eta \eta^2$ is our $k_{thrust} \omega^2$, and it uses no thrust coefficient that would need a mapping.

The $k_z$ entry stands for thrust lost to flow along the axis, so the wake of another drone and a descent are left out of it when the wake or the vortex ring state term works out that thrust itself. With the wake on, its axial airspeed leaves out $\mathbf w_i$. With the vortex ring state on, a descent counts as no axial airspeed.

The coefficients are for a rotor speed in rad/s and an airspeed in m/s. All three are guesses. They are the Hummingbird values of the RotorPy repository, scaled to the 5 inch rotor with its thrust constant over its radius, which is $1.563 \times 10^{-6}$ N s²/rad² over 0.0635 m here.

| coefficient | name in `ROTOR_AERO` | unit | source |
|---|---|---|---|
| $k_d$, drag in the rotor plane | `drag` | N s²/rad/m | A guess from $1.19 \times 10^{-4}$ of the Hummingbird |
| $k_z$, thrust lost with flow along the rotor axis | `inflow` | N s²/rad/m | A guess from $2.32 \times 10^{-4}$ of the Hummingbird |
| $k_{flap}$, blade flapping moment | `flap` | N s²/rad | A guess, and RotorPy sets it to zero for both of its vehicles |

## Thrust

Kernel `rotor_thrust` in `aeriea/rotor_aero.py` writes the thrust of every rotor of every running drone as the rotor law times one factor per term that is on:

$$T = k_{thrust} \, \omega^2 \, F_{wake} \, F_{vrs} \, F_{ground}$$

A rotor slower than 1 rad/s has no hover induced velocity to measure the flow with, so all three factors stay one there.

### Wake

Flag `wake`. The source is AeroDynamicModeling.pdf, equation 6 on page 3. The thrust changes by $-b_v v_{on} \omega^2$ in a flow $v_{on}$ from above, which here is the wind of the other wakes along the rotor axis. The bounds are the ones of the task.

$$F_{wake} = \mathrm{clip}\left(1 - \frac{b_v v_{on}}{k_{thrust}} + \sigma_w \min\left(\frac{|R^\top \mathbf w_i|}{v_h}, 1\right) n, \; F_{low}, \; F_{high}\right)$$

$n$ is a standard normal draw for each rotor and step. $F_{low}$ and $F_{high}$ are `WAKE["thrust_clamp"]`.

| constant | name | source |
|---|---|---|
| $b_v$ in N s³/(m rad²), thrust lost with flow from above | `ROTOR_AERO["thrust_decay"]` | $b_v$ of Jain. A guess that keeps the 4.8 % of the thrust per m/s their large quadcopter loses, which their figure 7 implies |
| $\sigma_w$, spread of the thrust noise in a wake as fast as the hover induced velocity | `ROTOR_AERO["wake_turbulence"]` | Off by default |

### Vortex ring state

Flag `vrs`. The source is Johnson, NASA TP-2005-213477.pdf. The induced velocity $v$ comes from table 3 on printed page 23 as

$$v = \kappa \left(v_{base} + f \, \Delta v\right)$$

printed page 14, read from a table over $V_x$ and $V_z$ in hover induced velocities $v_h = \sqrt{T / (2 \rho A)}$, with $V_z$ positive in climb. Its thrust coefficient is ours, $C_T = T / (\rho A (\Omega R)^2)$.

Johnson gives no thrust for a rotor of fixed pitch, so the thrust follows the inflow through the disc in a line, as his blade element relation on printed page 3 does:

$$\frac{T}{T_0} = 1 - s \left( (V_z + v) - (V_z + v)_{level} \right)$$

The slope $s = 2 k_z / \sqrt{2 \rho A k_{thrust}}$ makes it meet the $k_z$ term of RotorPy at the hover, and it is a choice of this code. So is the thrust noise, which grows with the inflow the vortex ring state adds. In a descent, $V_z < 0$, the factor is

$$F_{vrs} = \mathrm{clip}\left(\frac{T}{T_0} + \sigma_v \frac{f \Delta v}{\Delta v_{peak}} n_v, \; F_{low}, \; F_{high}\right), \qquad \Delta v_{peak} = \lambda_X - (z_{X,0} + 2)$$

$\Delta v_{peak}$ is the inflow the model adds at point X in axial flow, where momentum theory gives 2. The noise $n_v$ of each rotor keeps going in every state, so it is there when the rotor enters the vortex ring:

$$n_v \leftarrow k \, n_v + \sqrt{1 - k^2} \, \xi, \qquad k = \max\left(1 - r_n \frac{v_h}{R_r} \Delta t, 0\right)$$

$\xi$ is a standard normal draw and $\Delta t$ the physics step. $F_{low}$ and $F_{high}$ are `VRS["thrust_clamp"]`.

| constant | name | source |
|---|---|---|
| $\kappa$, inflow factor | `VRS["kappa"]` | Johnson |
| $r_n$, rate of the noise | `VRS["noise_rate"]` | A guess |
| $F_{low}$ and $F_{high}$ | `VRS["thrust_clamp"]` | A guess |
| $f$, factor on the inflow the vortex ring state adds | `ROTOR_AERO["vrs_inflow"]` | Johnson |
| $\sigma_v$, spread of the thrust noise where the vortex ring state adds the most inflow, as a share of the thrust | `ROTOR_AERO["vrs_fluctuation"]` | A guess, since the tests Johnson reviews show peaks from 15 to 80 % of the thrust |

#### Inflow of the model

`aeriea/vrs_inflow.py` works out $v_{base}$ and $\Delta v$ on the host with the algorithm of table 3 of Johnson, on printed page 23 with the points of table 4 on page 24. The last segment ends at point E as the text on page 14 says, and the values at N and X are the ones of axial flow, which is the reading that gives figure 39. Every speed is over the hover induced velocity, with $z = V_z / v_h$ and $x = V_x / v_h$.

Momentum theory of forward flight, section Rotor Inflow on printed page 3, is

$$v = \frac{1}{\sqrt{x^2 + (z + v)^2}}$$

Squared, it is $v^4 + 2 z v^3 + (x^2 + z^2) v^2 - 1 = 0$, which `momentum` solves through its companion matrix and takes the largest or the smallest positive root. Its slope by $z$ comes from the implicit derivative:

$$\frac{dv}{dz} = -\frac{v (z + v)}{x^2 + (z + v)^2 + v (z + v)}$$

**Baseline.** Above $z = 0$ or beyond $x = x_C$ the baseline is momentum theory, on its upper root for $z > -1.9$. Below, the ends of the baseline move with the in-plane speed:

$$z_A = z_{A,0} + 0.2 \left(\frac{x}{x_C}\right)^2, \qquad z_B = z_{B,0} + 0.2 \left(\frac{x}{x_C}\right)^2$$

and for $x / x_C > 0.5$ also $z_B \leftarrow z_B + 0.7 (z_A - z_B) (2 x / x_C - 1)^3$. Between $z_B$ and $z_A$ the baseline is the cubic $b z + c z^2 + d z^3$ that meets the upper root at $z_A$ in value and slope and the lower root at $z_B$ in value. Outside it is momentum theory, on the upper root at or above $z_A$ and on the lower root at or below $z_B$.

**Added inflow.** It is zero in climb and beyond $x = x_M$. Below, with $\ell = 1 - (x / x_M)^2$, the points move as

$$z_N = \tfrac12 (z_{N,0} + z_{X,0}) + \tfrac12 (z_{N,0} - z_{X,0}) \, \ell^{0.2}, \qquad z_X = \tfrac12 (z_{N,0} + z_{X,0}) - \tfrac12 (z_{N,0} - z_{X,0}) \, \ell^{1.5}$$

$$z_D = z_{D,0}, \qquad z_E = z_{E,0} + (z_X - z_{X,0})$$

The inflow of axial momentum theory at N and X is what the model lifts to its own values $\lambda_N$ and $\lambda_X$ there, faded out towards M:

$$\Delta_N = \left(\lambda_N - (z_{N,0} + v_{mom}(z_{N,0}, 0))\right) \sqrt{1 - (x / x_M)^6}$$

and the same for $\Delta_X$. The whole inflow $z + v_{base} + \Delta v$ is level at N and X, which is the stability boundary, so the slope of $\Delta v$ there is $-(1 + dv/dz)$ of momentum theory. Between $z_E$ and $z_D$ three cubics in $z$ meet these conditions, and $\Delta v$ is zero outside:

| segment | conditions |
|---|---|
| $z_N \le z < z_D$ | $\Delta v = 0$ and level at $z_D$, value $\Delta_N$ and slope at $z_N$ |
| $z_X \le z < z_N$ | value $\Delta_N$ and slope at $z_N$, value $\Delta_X$ and slope at $z_X$ |
| $z_E < z < z_X$ | no constant term, value $\Delta_X$ and slope at $z_X$, $\Delta v = 0$ at $z_E$ |

`inflow_table` tabulates both on the grid `VRS_GRID` for the lookup on the device, given as the lowest value, the highest value, and the number of points of the in-plane and the axial speed.

| point | name in `VRS_MODEL` | meaning |
|---|---|---|
| A and B | `z_a`, `z_b` | End the baseline curve |
| D, N, X, and E | `z_d`, `z_n`, `inflow_n`, `z_x`, `inflow_x`, `z_e` | Shape the added inflow |
| C and M | `x_c`, `x_m` | In-plane speeds |

All of them are table 4 of TP-2005-213477, with every speed over the hover induced velocity.

### Ground effect

Flag `ground`. The source is AFM_TR_11-17.pdf, the ground effect of Cheeseman and Bennett with the forward flight form of Leishman. Equation 3 on page 5 is

$$\frac{T_{IGE}}{T_{OGE}} = \frac{1}{1 - \left(\dfrac{\cos\chi}{4 Z / R_r}\right)^2}$$

with the wake angle of equation 7 on page 6,

$$\cos\chi = \frac{2}{C_T} \left( \sqrt{\mu^4 + \frac{C_T^2}{4}} - \mu^2 \right), \qquad \mu = \frac{\sqrt{v_{a,x}^2 + v_{a,y}^2}}{\omega R_r}$$

and equation 2 on page 4 keeps $Z / R_r$ above 0.25. The airspeed is the one of the world wind alone. The hover limit of its equation 4 shows its $C_T$ is twice ours, $2 T / (\rho A (\Omega R)^2)$, which is the constant $2 k_{thrust} / (\rho \pi R_r^4)$ for this rotor.

$Z$ is the distance from the hub to the floor along the rotor axis, from one ray per rotor at the geoms of group 0 in `aeriea/ground_rays.py`. Group 0 holds the floor and no part of a drone. The rays reach $Z_{reach}$ rotor radii, and the gain fades to nothing over the last $Z_{fade}$ of them:

$$\frac{T_{IGE}}{T_{OGE}} = \frac{1}{\max\left(1 - \left(\dfrac{\cos\chi}{4 \max(Z / R_r, \; Z_{low})}\right)^2, \; 1 / c\right)}$$

$$F_{ground} = 1 + g \left( \frac{T_{IGE}}{T_{OGE}} - 1 \right) \min\left(\frac{Z_{reach} - Z / R_r}{Z_{fade}}, 1\right) \quad \text{for} \quad 0 \le Z / R_r < Z_{reach}$$

The thrust ratio is capped at $c$, since it has no bound there. The cap is a guess.

| constant | name |
|---|---|
| $Z_{reach}$, rotor radii the rays reach | `GROUND["reach"]` |
| $Z_{fade}$, rotor radii over which the gain fades | `GROUND["fade"]` |
| $Z_{low}$, lowest height in rotor radii, 0.25 of the source | `GROUND["lowest"]` |
| $c$, cap of the thrust ratio | `GROUND["cap"]` |
| $g$, factor on the thrust the ground adds | `ROTOR_AERO["ground_gain"]` |

## Wake of the rotors

Flag `wake`, `aeriea/rotor_wake.py`. The source is 2507.09463v1.pdf of Kiran, Ayanian, and Breuer. Every rotor sheds particles, and the rotors of the other drones in its world feel them as the wind $\mathbf w_i$.

### Emission

Its downwash is a jet along the vehicle axis in air at rest, with the half-width of equation 3 on page 6 and the centreline velocity of equation 4 on page 7, scaled by the induced velocity of equation 1 on page 5. It gives the jet no share of the velocity of the vehicle. So a particle starts at the rotor hub with the jet velocity alone, in the world frame, and stays behind a rotor that flies on. The jet starts with $g_j$ times the induced velocity $v_i$ down the rotor axis. $v_i$ solves the relation of Glauert the task gives,

$$v_i = \frac{v_h^2}{\sqrt{V^2 + v_i^2}}$$

in closed form, with $v_h = \sqrt{T / (2 \rho A)}$ from the thrust of now and $V$ the airspeed of the hub:

$$v_i^2 = \tfrac12 \left( \sqrt{V^4 + 4 v_h^4} - V^2 \right)$$

A stopped rotor, like the one of a parked drone, has no wake.

### Start speed of the jet

A jet with the profile of equation 5 on page 7,

$$u = \frac{u_0}{\left(1 + (\sqrt2 - 1) \xi^2\right)^2}$$

and the half-width $r$ carries the momentum flux $\rho$ times the integral of $u^2$ over its area, which is $\rho \pi u_0^2 r^2 / (3 (\sqrt2 - 1))$. The thrust of a hovering rotor is $T = 2 \rho A v_i^2$ with $A = \pi R_r^2$, equation 1 on page 5. The two are equal for

$$u_0 = v_i \frac{R_r}{r} \sqrt{6 (\sqrt2 - 1)} = g_j \, v_i$$

with $r$ the half-width at the rotor. That is $1.49 \, v_i$ here, where figures 7b and 9 show a peak of about 1.0 and the far wake of momentum theory has 2. A rotor that flies keeps the factor on its own $v_i$, which is a choice of this code.

### Wind of the wakes

A particle slows with the way $s$ it has come as the centreline of a turbulent jet does in equation 4 on page 7,

$$u = \frac{u_0 \, a}{s + a}$$

where $a$ is the distance to the virtual origin of table I. Integrating $\dot s = u$ over the age $t$ of the particle gives its way:

$$(s + a)^2 = a^2 + 2 u_0 a t$$

Its half-width grows as in equation 3 on page 6, $r = S (s + a)$, which holds beyond the merge point $z_m$ of that page alone. On the way to it figure 8 on page 6 shows a half-width that stays about the same, so it is held at its value of the merge point:

$$r = S \left( \max(s, z_m) + a \right)$$

Across a steady jet the particles add up to the profile of equation 5 on page 7, $u / (1 + (\sqrt2 - 1) \xi^2)^2$ with $\xi$ the distance from the axis over $r$. For that each particle is felt with the same bracket to the power $-5/2$, times its share of the way along the jet. The particles of one emission lie $u \, \Delta t_p$ apart along the jet, and the share carries the factor $3 \sqrt{\sqrt2 - 1} / 4 = 0.4827$:

$$\mathbf w_i \mathrel{+}= \frac{0.4827 \, u \, \Delta t_p}{r \left(1 + (\sqrt2 - 1) \xi^2\right)^{5/2}} \, \frac{a}{s + a} \, \mathbf u_0$$

The paper fits one merged jet per vehicle, and here every rotor sheds its own particles and their winds add, which is a choice of this code. Both kernels run once every emission period.

### Constants

The time between two emissions, the particles of one, and their lifetime are the guesses of the task. The spread $S$ and the virtual origin in lengths $l$ are table I of Kiran, Ayanian, and Breuer, and $l$ is a guess for this frame, half the mean distance between neighbouring rotors. The merge point in lengths $l$ is the one of their page 6, and a jet keeps its half-width of there on the way to it. A particle is left out beyond `cut` half-widths, where it adds less than a thousandth of what it adds at its centre.

| constant | name in `WAKE` | unit |
|---|---|---|
| Time between two emissions | `period` | s |
| Particles of one emission | `per_emission` | |
| Lifetime of a particle | `lifetime` | s |
| Spread $S$ | `spread` | |
| Virtual origin $a / l$ | `origin` | lengths $l$ |
| Length $l$ | `length` | m |
| Merge point $z_m / l$ | `merge` | lengths $l$ |
| Cut | `cut` | half-widths |
| Bounds of $F_{wake}$ | `thrust_clamp` | |
