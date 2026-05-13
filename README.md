# Stochastic Backstepping for Dynamic Hedge Execution

<p align="center">
  <img src="animations/HedgeBacksteppingLOBScene.gif" alt="position tracking animation" width="700">
</p>
<p align="center">
  <em>System animation.</em>
</p>

This project studies stochastic backstepping control for a dynamic hedge-execution model. A trader must track a moving hedge target $q^\star(X,Y)$, where $X$ is the log mid-price and $Y$ is a stochastic volatility factor. The actual inventory $q$ cannot be changed directly; it evolves through an inertial trading-rate state $r$, and the control input $u$ acts as an order-flow acceleration command.

<p align="center">
  <img src="animations/orderbook_animation.gif" alt="synthetic order book animation" width="700">
</p>
<p align="center">
  <em>Left: synthetic order book animation. Right: controlled position tracking.</em>
</p>

The proposed controller is a stochastic backstepping feedback. It stabilizes the tracking errors in the practical mean-square sense and is compared against no control, naive PD execution, feedforward PD without backstepping, and weak-gain backstepping.

<p align="center">
  <img src="animations/position_tracking_animation.gif" alt="position tracking animation" width="700">
</p>
<p align="center">
  <em>Tracking animation: the proposed controller drives the inventory toward the stochastic target while the Lyapunov-generator gap remains nonnegative.</em>
</p>

## Why Backstepping?

In a limit-order-book setting, the hedge inventory does not jump directly to the desired target. Orders must first pass through market microstructure: queue priority, finite liquidity at the best quotes, temporary imbalance, and execution latency all create inertia between the command and the realized position change.

In this model, that inertia is represented explicitly by the trading-rate state $r_t$. The controller does not act on inventory $q_t$ directly; it acts on the acceleration-like input $u_t$, which then changes $r_t$, and only through $r_t$ does the position evolve. 

<p align="center">
  <img src="figures/main/00_market_microstructure_motivation.png" alt="market microstructure motivation" width="700">
</p>
<p align="center">
  <em>Market microstructure motivation: finite liquidity and execution frictions create inertial position dynamics, so the hedge inventory cannot be controlled directly in one step.</em>
</p>

## Problem Definition

The objective is to track a stochastic hedge target

```math
q_t^\star = q^\star(X_t,Y_t)
```

with the actual hedge inventory $q_t$. The controlled execution plant is

```math
dq_t = r_t\,dt,
```

```math
dr_t =
\left(u_t-\gamma_r r_t-\chi_r r_t^3\right)dt+\sigma_r\,dW_t^r.
```

The state used by the simulator is

```math
\xi_t =
\begin{bmatrix}
X_t\\Y_t\\q_t\\r_t
\end{bmatrix},
```

and the scalar control input is $u_t$.

The control goal is not exact pathwise convergence, because the target is stochastic. The goal is practical mean-square tracking:

```math
E\left[\| \eta_t \|^2\right]
\le
C e^{-\lambda t}E\left[\|\eta_0\|^2\right]+M,
```

where

```math
\eta_t =
\begin{bmatrix}
e_t\\z_t
\end{bmatrix}.
```

## Market Model

The market factors are the log mid-price $X_t=\log S_t$ and the volatility factor $Y_t$:

```math
dX_t=b_X(Y_t)dt+\sigma_X(Y_t)dW_t^S,
```

```math
dY_t=b_Y(Y_t)dt+\sigma_Y dW_t^Y.
```

The Brownian drivers satisfy

```math
d\langle W^S,W^Y\rangle_t=\rho\,dt,
\qquad
|\rho|<1,
```

and $W^r$ is independent of the market Brownian factors.

The coefficients are

```math
b_X(Y)=\mu-\frac{1}{2}\nu(Y),
\qquad
\sigma_X(Y)=\sqrt{\nu(Y)},
```

```math
b_Y(Y)=\kappa_Y(\bar Y-Y),
```

with bounded logistic variance

```math
\nu(Y)=
\nu_{\min}
+
(\nu_{\max}-\nu_{\min})
\frac{1}{1+e^{-Y}}.
```

The hedge target is

```math
q^\star(X,Y)
=
\tanh\left(\beta_X(X-X_{\rm ref})+\beta_Y(Y-Y_{\rm ref})\right).
```

## Mathematical Specification

Let $L_{XY}$ denote the infinitesimal generator of $(X_t,Y_t)$. For a smooth function $\phi(X,Y)$,

```math
L_{XY}\phi =
b_X\partial_X\phi
+b_Y\partial_Y\phi
+\frac{1}{2}\nu\,\partial_{XX}\phi
+\rho\sqrt{\nu}\sigma_Y\,\partial_{XY}\phi
+\frac{1}{2}\sigma_Y^2\,\partial_{YY}\phi.
```

By Ito's formula,

```math
dq_t^\star
=
A_t\,dt+B_{S,t}dW_t^S+B_{Y,t}dW_t^Y,
```

where

```math
A_t=L_{XY}q^\star(X_t,Y_t),
```

```math
B_{S,t}=\partial_X q^\star(X_t,Y_t)\sqrt{\nu(Y_t)},
\qquad
B_{Y,t}=\partial_Y q^\star(X_t,Y_t)\sigma_Y.
```

The implementation computes analytic derivatives of $q^\star$ up to third order. The term

```math
a_{A,t}=L_{XY}A(X_t,Y_t)
```

is evaluated numerically by centered finite differences of $A$. The mathematical appendix gives the exact continuous-time derivation.

## Backstepping Coordinates

Define the tracking error

```math
e_t=q_t-q_t^\star.
```

Then

```math
de_t
=
(r_t-A_t)dt
-B_{S,t}dW_t^S
-B_{Y,t}dW_t^Y.
```

If $r_t$ were a direct control, a natural virtual stabilizing rate would be

```math
r_t^\star=A_t-c_1e_t,
\qquad c_1>0.
```

Since $r_t$ is a state, define the backstepping error

```math
z_t=r_t-r_t^\star
=r_t-A_t+c_1e_t.
```

Thus

```math
de_t
=
(z_t-c_1e_t)dt
-B_{S,t}dW_t^S
-B_{Y,t}dW_t^Y.
```

## Control Law

The proposed stochastic backstepping controller is

```math
u_t =
\gamma_r r_t
+\chi_r r_t^3
+a_{A,t}
+c_1^2e_t
-e_t
-(c_1+k)z_t,
\qquad k>0.
```

Substituting this feedback into the full execution plant gives the closed-loop error dynamics

```math
de_t
=
(z_t-c_1e_t)dt
-B_{S,t}dW_t^S
-B_{Y,t}dW_t^Y,
```

```math
dz_t
=
(-e_t-kz_t)dt
-(B_{A,S,t}+c_1B_{S,t})dW_t^S
-(B_{A,Y,t}+c_1B_{Y,t})dW_t^Y
+\sigma_r dW_t^r.
```

The implementation simulates the full physical plant $(X,Y,q,r)$, computes $e$ and $z$ from the current state, applies $u_t$, and integrates with Euler-Maruyama.

## Lyapunov Analysis

Use

```math
V(e,z)=\frac{1}{2}e^2+\frac{1}{2}z^2.
```

Define

```math
B_t=
\begin{bmatrix}
B_{S,t}\\B_{Y,t}
\end{bmatrix},
\qquad
C_t=
\begin{bmatrix}
B_{A,S,t}+c_1B_{S,t}\\
B_{A,Y,t}+c_1B_{Y,t}
\end{bmatrix},
```

and

```math
R=
\begin{bmatrix}
1&\rho\\
\rho&1
\end{bmatrix}.
```

The Ito noise floor is

```math
D_t=
\frac{1}{2}B_t^TRB_t
+
\frac{1}{2}C_t^TRC_t
+
\frac{1}{2}\sigma_r^2.
```

For the proposed feedback, the generator identity is

```math
LV(e_t,z_t)
=
-c_1e_t^2-kz_t^2+D_t.
```

Let

```math
\lambda=2\min\{c_1,k\}.
```

Then

```math
LV(e_t,z_t)
\le
-\lambda V(e_t,z_t)+D_t.
```

If $\sup_t E[D_t] \le d$, the theorem gives

```math
E[V(e_t,z_t)]
\le
e^{-\lambda t}E[V(e_0,z_0)]
+
\frac{d}{\lambda}(1-e^{-\lambda t}),
```

and therefore

```math
E[e_t^2+z_t^2]
\le
e^{-\lambda t}E[e_0^2+z_0^2]
+
\frac{2d}{\lambda}(1-e^{-\lambda t}).
```

The Markov probability consequence is

```math
\limsup_{t\to\infty}
P(\sqrt{e_t^2+z_t^2}\ge\epsilon)
\le
\min\left\{1,\frac{2d}{\lambda\epsilon^2}\right\}.
```

## Algorithm Listing

For one simulated trajectory:

1. Initialize $X_0$, $Y_0$, $e_0$, $z_0$.
2. Convert the error initial condition into physical initial state:
   $q_0 = q^\star(X_0,Y_0) + e_0$,
   $r_0 = z_0 + A(X_0,Y_0) - c_1 e_0$.
3. At each time step compute $q^\star(X,Y)$, $A = L_{XY} q^\star$, $e = q - q^\star$, and $z = r - A + c_1 e$.
4. Evaluate $a_A = L_{XY} A$.
5. Apply the stochastic backstepping control law $u$.
6. Sample correlated Brownian increments $dW^S$, $dW^Y$, $dW^r$.
7. Integrate the full plant $(X,Y,q,r)$ with Euler-Maruyama.
8. Record $V$, $D$, $LV$, $-\lambda V + D$, the generator gap, control effort, and tracking errors.
9. Repeat over Monte Carlo paths.
10. Generate main plots, probability diagnostics, animations, and baseline comparison plots.

## Experimental Setup

Default parameters are stored in `configs/default.json`.

Important values:

- $\rho = -0.45$;
- $\kappa_Y = 1.8$;
- $\sigma_Y = 0.45$;
- $\nu_{\min} = 0.006$;
- $\nu_{\max} = 0.060$;
- $\beta_X = 1.15$;
- $\beta_Y = -0.80$;
- $\gamma_r = 2.0$;
- $\chi_r = 0.2$;
- $\sigma_r = 0.10$;
- proposed gains: $c_1 = 1.35$, $k = 1.65$;
- $\lambda = 2.7$;
- initial errors: $e_0 = 0.45$, $z_0 = -0.30$;
- horizon: $T = 6.0$;
- step size: $dt = 0.01$;
- main Monte Carlo paths: `100`;
- comparison Monte Carlo paths: `40`;
- probability threshold: $\epsilon = 0.8$.

## Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main proposed-controller experiment:

```bash
python run_main.py
```

Run the comparison:

```bash
python run_comparison.py
```

Render GIF animations:

```bash
python run_animations.py
```

Run everything:

```bash
python run_all.py
```

Generated outputs:

```text
figures/main/
figures/comparison/
animations/
```

## Results Summary

For the proposed stochastic backstepping controller, the main run gives:

```text
lambda = 2.700000
final e = -0.131963
final z = 0.057571
final V = 0.010364
min generator gap = 6.751284e-08
empirical d_hat = 0.155041
final E[V_T] = 0.030857
final convolution estimate = 0.041335
final uniform-d bound = 0.057423
alive fraction = 1.000
```

The nonnegative generator gap verifies the pointwise inequality

```math
LV \le -\lambda V + D
```

for the simulated proposed-controller trajectory.

<p align="center">
  <img src="figures/main/02_lyapunov_generator_check.png" alt="Lyapunov generator check" width="700">
</p>
<p align="center">
  <em>Generator check: the implemented stochastic backstepping trajectory satisfies the expected nonnegative gap between $-\lambda V + D$ and $LV$.</em>
</p>

<p align="center">
  <img src="figures/main/03_monte_carlo_mean_bound.png" alt="Monte Carlo mean bound" width="700">
</p>
<p align="center">
  <em>Monte Carlo diagnostics: mean Lyapunov energy decays to a practical stochastic noise floor. The convolution curve is an empirical estimate, while the uniform-d curve is the conservative bound implied by the theorem.</em>
</p>

<p align="center">
  <img src="figures/main/08_monte_carlo_spread_samples.png" alt="Monte Carlo spread samples" width="700">
</p>
<p align="center">
  <em>Monte Carlo sample paths: representative trajectories show how the tracking-error dispersion narrows over time under the closed-loop dynamics.</em>
</p>

<p align="center">
  <img src="figures/main/04_probability_bound.png" alt="Probability bound" width="700">
</p>
<p align="center">
  <em>Probability diagnostic from Markov's inequality: empirical threshold-exceedance probability is compared with bounds induced by the mean-square estimate.</em>
</p>

<p align="center">
  <img src="figures/main/05_phase_portrait_probability_radii.png" alt="Phase portrait probability radii" width="700">
</p>
<p align="center">
  <em>Error phase portrait: the sample path is shown with conservative Markov probability radii for the terminal mean-square estimate.</em>
</p>

## Comparison

1. No control: $u = 0$.
2. Naive PD execution: a direct PD acceleration command using the inventory error and current trading rate.
3. Feedforward PD, no backstepping: target-acceleration feedforward plus PD tracking, but without the backstepping error structure.
4. Weak-gain backstepping: the same structural controller with smaller gains.

<p align="center">
  <img src="figures/comparison/comparison_plots.png" alt="Controller comparison" width="700">
</p>
<p align="center">
  <em>Controller comparison: the proposed stochastic backstepping controller gives the smallest final mean Lyapunov energy among the tested methods while using moderate average control effort.</em>
</p>

<p align="center">
  <img src="figures/comparison/comparison_mean_spread.png" alt="Comparison mean spread" width="700">
</p>
<p align="center">
  <em>Mean-dispersion comparison: the proposed controller reduces the average tracking-error dispersion faster and keeps it below the baseline execution rules.</em>
</p>

<p align="center">
  <img src="figures/comparison/phase_ensembles.png" alt="Phase ensembles comparison" width="700">
</p>
<p align="center">
  <em>Phase-ensemble comparison: the backstepping controller concentrates trajectories closer to the origin, indicating tighter joint regulation of inventory and trading-rate errors.</em>
</p>

Comparison metrics:

| Controller | Final $E[V]$ | Final $E[\eta^\top \eta]$ | Tail RMS $e$ | Tail RMS $z$ |
|---|---:|---:|---:|---:|
| **Stochastic backstepping** | **0.036833** | **0.073666** | **0.239695** | **0.146399** |
| Feedforward PD, no backstepping | 0.066855 | 0.133710 | 0.246478 | 0.274952 |
| Naive PD execution | 0.057634 | 0.115267 | 0.300256 | 0.214790 |
| Weak-gain backstepping | 0.124623 | 0.249246 | 0.265915 | 0.441808 |
| No control | 0.254431 | 0.508862 | 0.449651 | 0.563667 |

Metric definitions:

- Final $E[V]$: final Monte Carlo mean of the Lyapunov function $V(e,z)=\tfrac12(e^2+z^2)$. This is the main aggregated stability metric; smaller is better.
- Final $E[\eta^\top \eta]$: final Monte Carlo mean of the squared error norm $\eta^\top\eta=e^2+z^2$. It measures the total tracking error energy at the end of the horizon; smaller is better.
- Tail RMS $e$: root-mean-square inventory tracking error over the terminal part of the simulation. It shows how closely the actual inventory follows the target in steady regime; smaller is better.
- Tail RMS $z$: root-mean-square backstepping-rate error over the terminal part of the simulation. It measures how well the actual trading rate tracks the virtual stabilizing rate; smaller is better.

Interpretation:

- No control gives the weakest tracking performance.
- Naive PD reduces inventory error but does not shape the backstepping rate error as effectively.
- Feedforward PD is stronger than naive PD in the aggregate error metrics, but it still lacks the Lyapunov backstepping cancellation.
- Weak-gain backstepping has the correct structure but converges more slowly and leaves a larger residual error.
- The proposed controller gives the best final $E[V]$ and best final $E[\eta^\top \eta]$ in this experiment.


## Code Structure

```text
.
|-- README.md
|-- requirements.txt
|-- math_appendix.pdf
|-- configs/
|   |-- default.json
|   |-- comparison.json
|   `-- animation.json
|-- figures/
|   |-- main/
|   `-- comparison/
|-- animations/
|   |-- orderbook_animation.gif
|   `-- position_tracking_animation.gif
|-- run_main.py
|-- run_comparison.py
|-- run_animations.py
|-- run_all.py
`-- src/
    |-- cli.py
    |-- core/
    |-- systems/
    |-- market/
    |-- execution/
    |-- controllers/
    |-- lyapunov/
    |-- simulation/
    |-- experiments/
    `-- visualization/
```

Module responsibilities:

- `core/`: shared array typing and validation helpers.
- `systems/`: ACM-style compatibility entrypoint for the hedge-execution plant.
- `market/`: market-factor coefficients, hedge target, derivatives, $A = L_{XY} q^\star$, and numerical $a_A = L_{XY} A$.
- `execution/`: physical plant helpers and conversion from $(X,Y,q,r)$ to errors $(e,z)$.
- `controllers/`: proposed stochastic backstepping controller and baselines.
- `lyapunov/`: Ito noise floor, generator identity, and mean-bound utilities.
- `simulation/`: correlated Brownian increments, Euler-Maruyama plant simulation, Monte Carlo aggregation.
- `experiments/`: configuration loading, controller construction, main/comparison experiment assembly.
- `visualization/`: plots, comparison dashboard, and GIF animations.
- root scripts: reproducible command-line entry points.

## Important Limitations

1. The mathematical theorem is continuous-time. The simulator uses Euler-Maruyama discretization.
2. The exact feedback contains $a_A = L_{XY} A$; the implementation evaluates this term by centered finite differences. This is documented and isolated in `market/target.py`.
3. The convolution curve in the Monte Carlo plot is an empirical convolution estimate based on finite samples. The uniform-d bound is the theorem-style conservative estimate.
4. The synthetic limit-order-book animation is not part of the theorem. It is included only to make the hedge-execution interpretation visually clear.

## Use of AI Assistance

AI tools were used as supporting assistants in the preparation of this project. In particular, they were used for:

- formatting and polishing LaTeX code for mathematical statements and proofs;
- improving repository presentation and README organization;
- assisting with the generation and refinement of project animations,
- assisting with plots generation.
