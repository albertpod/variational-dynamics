# Revised inference and control benchmark

[Upstream revision 2822fc85afa615310640decb9914ce4c8f76ebf9](https://github.com/albertpod/variational-dynamics/tree/2822fc85afa615310640decb9914ce4c8f76ebf9) · Independent follow-up · MuJoCo 4.2.0 · Python 3.11.18 · NumPy 1.26.4

## Main result

**The previously reported 15-point landing advantage over joint EKF remains absent.** Structured variational message passing with the audited linear-response policy (structured LR) and joint extended Kalman filtering (EKF) each landed 80/80 trials without a spill. Structured LR gave smaller average settling error and lower log-parameter error. EKF gave less peak swing and lower average forecast errors. The best choice depends on the task.

This is a new experiment on previously examined seeds. Both physical corrections are retained. The solver, diffusion timing, forecast targets and metrics changed. Earlier results cannot be subtracted from these scores to isolate an individual change. The control and prediction protocols, original [design record](PROTOCOL.md), [numerical checks](NUMERICS.md), and [reproduction guide](README.md) are included.

## Physical corrections in isolation

Before changing inference or scoring, we repeated the seven original methods with the original tuning. [Matched conditions](results/physics/factorial.csv) include the original release and damping, each correction separately and both corrections together. Each correction alone removed the same 12 joint EKF failures. The observed effects cannot be added. [Physical checks](results/physics/native.csv), [control results](results/physics/summary.csv) and [recorded-input forecasts](results/physics/forecast-means.csv) refer to that earlier protocol. The revised protocol below changes additional variables.

## Control

All 640 cases completed 225 ticks. The seven original methods contribute 560 trials. A new mean-field LR arm adds 80. No original method was dropped. Each method received the same seed set across four regimes. The landing rule uses mean tip error below 2 cm and mean speed below 4 cm/s over the last 15 ticks, plus peak swing at most 40° at control ticks. The stricter sensitivity check requires both limits at each of those ticks and swing within the limit at every simulation substep.

| Method | Landings / 80 | Stricter / 80 | Spills | Mean tail error, cm | Mean peak, degrees | Mean log-parameter error |
|---|---:|---:|---:|---:|---:|---:|
| Structured LR | 80 | 80 | 0 | 0.331 | 14.10 | 1.156 |
| Joint EKF | 80 | 79 | 0 | 0.390 | 13.28 | 1.367 |
| Mean field with LR policy | 80 | 76 | 0 | 0.585 | 14.07 | 1.861 |
| Structured LR with certainty-equivalent planning | 79 | 79 | 0 | 0.352 | 18.43 | 1.005 |
| Raw structured | 74 | 65 | 0 | 0.634 | 13.81 | 1.096 |
| Raw mean field | 64 | 63 | 0 | 1.424 | 13.91 | 1.503 |
| Static VMP | 47 | 47 | 11 | 10.741 | 23.83 | 1.315 |
| Oracle | 80 | 80 | 0 | 0.466 | 12.46 | 0 |

Structured LR minus EKF was −0.059 cm [−0.095, −0.023] in mean settling error, +0.824° [0.623, 1.020] in peak swing, and −0.210 [−0.342, −0.082] in Euclidean error of the three log parameters. Small differences can be statistically consistent across seeds without being operationally important. Perfect observed landing counts do not establish safety or population equivalence.

**What the added arm shows.** With LR disabled, preserving endpoint dependence improved success by 12.5 percentage points [3.75, 20.0]. With the LR policy enabled, both endpoint choices reached 80/80. The interaction was −12.5 points [−20.0, −3.75]. On the stricter measure the interaction was +2.5 [−7.5, 12.5]. Binary ceiling effects and different fallback rates limit any mechanistic conclusion. Comparing structured LR with raw mean field changes two variables.

**The LR label describes a policy.** Structured LR accepted the response on 17,767/18,000 control updates (98.71%). Its other 233 updates used conditional covariance at active bounds. Mean-field LR accepted only 7,557/18,000 (41.98%). Its other 10,443 updates hit a bound. Static VMP had 350 bound fallbacks and two symmetry rejections. No eigenvalue flooring was used. All accepted updates were interior, locally stable, symmetric within the specified tolerance and positive definite. Reporting the mean-field arm as uniformly calibrated would misrepresent this run.

**Solver sensitivity.** Seven first-pass episodes (four static, three mean-field LR) initially failed the iteration budget. Those records are [preserved](results/first-pass-failures.json). Deterministic alternate starts resolved eight difficult ticks across these episodes. Restart selection uses residual alone. Counting unresolved first-pass cases as failures gives 77/80 for mean-field LR and 47/80 for static VMP. All final solutions met the projected residual threshold. This checks stationarity of the chosen iteration, not global optimality.

**Timing.** Parallel worker wall measurements separate planning and estimation and exclude simulation. Structured LR averaged 8.81 ms planning and 1.12 ms estimation, with a combined 95th percentile of 11.47 ms. There were 22 ticks over 40 ms. Worker contention, scheduling and the different implementation limit comparisons with the paper. These measurements do not certify a hard deadline.

[Control table](results/summary.csv) · [Every episode](results/episodes.csv) · [Paired differences](results/paired.csv) · [Factorial comparisons](results/factorial.csv) · [Audit counts](results/diagnostics.csv) · [Timing](results/timing.csv)

## Forecasting

All 3,840 origin scores were valid. There are six estimators, four regimes, ten seeds, four origins and four horizons. The five original estimators give 800 method–trajectory–horizon aggregates and the added method gives 160 more. Each plan is computed from the observation at issue time and the shared nominal model. An isolated copy of the plant executes that fixed sequence. The prefixes still use the original feedback experiment. No prediction window crosses the shift.

| Steps | Position RMSE cm, LR / EKF | Angle RMSE degrees, LR / EKF | NLL per coordinate, LR / EKF | Marginal coverage %, LR / EKF |
|---|---:|---:|---:|---:|
| 1 | 0.561 / 0.505 | 0.614 / 0.570 | −3.527 / −3.584 | 91.9 / 91.9 |
| 5 | 1.132 / 0.871 | 0.899 / 0.832 | −2.997 / −3.122 | 95.9 / 94.8 |
| 10 | 1.827 / 1.294 | 1.181 / 1.073 | −2.607 / −2.782 | 95.3 / 93.9 |
| 25 | 4.135 / 3.202 | 1.360 / 1.097 | −2.034 / −2.260 | 99.2 / 99.5 |

At 25 steps, structured LR minus EKF was +0.933 cm [0.409, 1.482] and +0.262° [0.152, 0.386]. Several shorter-horizon angle intervals include zero. Nominal 95% marginal coverage can mask poor joint calibration. At one step the 4D nominal 95% ellipsoid covered 84.4% for structured LR and 85.6% for EKF. At 25 steps it covered 98.8% and 99.4%, respectively. Both methods show undercoverage at the short horizon and overcoverage at the long horizon.

No NLL cap, artificial covariance jitter or forecast mean clipping was applied. For raw mean field the one-step mean NLL was 1,981.14. These scores use meters and radians for density calculations. The position and angle errors are separately pooled before taking the root. A second calculation of each likelihood agreed to 7.28e−12 absolute error. A test changed later sensor readings without altering any of the 24 earlier forecasts. A fault at step six affected only the two longer horizons in that branch.

[Forecast design](FORECAST.md) · [All methods](results/forecast-summary.csv) · [Origin scores](results/scores.csv) · [Paired intervals](results/forecast-paired.csv) · [Joint coverage](results/joint-calibration.csv)

## Identification and calibration

The full foundations grid contains 250 scalar and 180 vector datasets. Every iterative fit passed separate mean and covariance convergence checks. Each learned matrix was scored on 400 fresh observation pairs and against the analytic population distribution. Covariance-active structured VMP beat mean field on 180/180 finite test sets and on 179/180 population comparisons. This supports the qualitative prediction finding independently of the original in-sample score. Test and population loss were recomputed to within 7.11e−15 nats.

Point-map LR increased vector marginal coverage from 50.90% to 95.84%. The point-map estimates are identical before and after covariance calibration, so their plug-in predictive scores are identical. Covariance-active VMP is reported separately. The scalar covariance-active estimate was iterated to stationarity and is distinct from the plotted point-map estimator. [Foundations report](FOUNDATIONS.md) · [Vector evidence](results/foundations/vector_calibration.csv)

## How the corrected inference works

The simulator preserves position and velocity at each mass/gain change. The planar predictor uses the torque-consistent damping equation and derivative. The EKF, VMP parameter prior and forecast model all apply parameter diffusion before the physical transition. The original random walks, cost matrices, planning horizon, controller limits and noise scales remain fixed.

For this benchmark, [the new solver](solver.py) constructs one affine map at the incoming state and parameter means per observation. It keeps that specific map fixed during the local solve. The earlier code relinearized during updates and then ignored that dependence in the derivative. Here the map is exogenous to the current solve. The nine local variables are the three parameter means and six distinct conditional covariance entries. Both structured and mean-field modes solve the same mean equations with their respective endpoint covariance updates. Conditional and LR arms share the solver.

The joint response differentiates all nine variables and both endpoint and parameter outputs with respect to three parameter and eight next-state natural perturbations. It retains the state–parameter cross block for forecasting. In filtering, VMP still uses independent incoming state and parameter marginals at the next tick. This is a projection approximation. A fixed point at an active bound receives conditional covariance. It is not an exact truncated Gaussian. The full Jacobian has no role in deciding the stability of constrained solutions beyond the recorded projected residual. These limits are especially relevant for mean field.

The [generic hierarchy](../ctransition/hierarchy.py) separately differentiates relinearization for callers that supply a changing lower map. It now rejects the unstable scalar test and returns 150.850543 and 10 on the two previously failing sensitivity cases. The specialized benchmark solver is independent of that generic implementation. Numerical checks also cover singleton shapes, NaN callbacks, large-offset cancellation and semidefinite control costs.

## Verification and limits

- A separate [plant implementation](independent.py) rebuilt the model from XML at release, recomputed swing from hinge coordinates and payload velocity from the body Jacobian, and reran every filter/controller from the seed. It matched all 144,000 ticks and all 3,840 forecast records. Maximum absolute discrepancies were zero for position error, 2.28e−13 cm/s for speed and 5.87e−10 degrees for swing. Every command and reported parameter error matched. This replay shares the algorithms and scoring code. It is independent of the first plant implementation, not an external laboratory replication.
- At 4 ms resolution the largest excess above the corresponding tick maximum was 0.7725°. No spill was missed by the 40 ms checks. [Replay checks](results/checks/validate.txt)
- Independent block-Gaussian updates matched 100 randomized cases. Direct perturbations of the generic endpoint calculations in both variational families, with six cases per family and two step sizes in eleven directions, agreed with the full response to within 3.96e−8 relative Frobenius error. All 12 upstream and numerical regression tests passed. [Response checks](results/checks/verify_response.txt)
- Intervals are unadjusted percentile bootstraps with 20,000 paired draws of whole seeds, 20 clusters for controls and ten for forecasts. Repeated origins and regimes share a cluster. They do not quantify transfer to new configurations. The methodology changed after a pilot and numerical recovery was introduced after seven first-pass failures. All cases were rerun with the final implementation in the independent plant.
- The revised outputs are separate from the historical archive. No full-scale physical deployment, hardware validation, external blind test, Lean build or video rerender was performed. A formal claim of general superiority, exact posterior recovery or certification would exceed this evidence.
