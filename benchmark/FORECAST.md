# Open-loop gantry forecasts

From the repository root, use `from benchmark import forecast`. Calling
`forecast.job(("severe_noise_shift", 7))` returns 96 rows plus filter diagnostics.
The six methods share one noisy prefix trajectory per regime and seed. At ticks
25, 45, 95 and 130 the filters have assimilated that tick's observation. No
updates after 130 are needed. The prefix uses the original smooth goal ramp,
decaying excitation, velocity feedback and ±8.5 command limits.

At each origin the planner starts at the latest noisy observation and runs
the feedback law against its own deterministic batch dynamics at the common
prior log-parameter mean. The only other inputs are the tick and public goal.
All 25 commands are fixed before copying the simulator. The copy advances under
these commands, discarding observations. Its true configurations at offsets
1, 5, 10 and 25 are the shared targets. The original simulator continues
with sensor feedback and its own RNG. The revised simulator refreshes constants
using scratch data at shifts and the predictor uses corrected pivot damping.
No scored window crosses the shift. Later prefixes include its consequences.

## Distribution and scores

Every method uses a first-order Gaussian approximation for the eight states
and three persistent log parameters. Start with the EKF's full covariance or
the VMP marginals and supplied cross block (zero when unavailable). At each
fixed action evaluate the nonlinear batch mean and propagate P as F (P + Q_parameter) Fᵀ + Q_state.
F has upper blocks A and G, lower blocks zero and identity. A is the analytic
state derivative and G uses centered differences with increments
1e-5 × (1 + |θᵢ|). Parameter drift occurs before the transition, matching the corrected EKF and VMP. State noise follows the transition. The static baseline uses the original near-zero parameter innovation variance of 1e-10 per coordinate. Cross terms persist even if initially
zero. This compares filters under a common prediction approximation.

Each successful row stores predicted minus true [x, y, angle x, angle y]
and its 4×4 predictive covariance S for latent truth, without sensor noise.
Position and angle MSE average each pair separately in m² and rad². For
group RMSE take the square root after averaging MSE across eligible rows.
Coverage is the fraction within 1.96 marginal standard deviations. NLL in
nats per coordinate is (4 log(2π) + log det S + errorᵀ S⁻¹ error) / 8,
evaluated by Cholesky in meters and radians. Its absolute value depends on
units. Predictions and scores receive no clipping, jitter or cap.

A failed row has null metrics and a reason. Filter failure invalidates that
method from that tick onward. Prediction or simulator failure invalidates
the remaining affected part of that fork. Score failure affects one row.
Report failure counts and compare paired valid rows. Origins and horizons
share data, so resample whole seed clusters for uncertainty estimates.

## Independent checks

[verify_forecast.py](verify_forecast.py) checks the 11-dimensional Jacobian against the scalar predictor and verifies the covariance with the two drift settings. It changes all later prefix observations after tick 25. All 24 earlier forecasts remain identical. A fault injected at prediction step six of the first fork changes only the 10- and 25-step scores there. A 100-unit residual retains loss above 50. The analysis independently recomputes each quadratic score from the saved covariance and error. Joint 95% coverage uses the four-dimensional chi-squared cutoff 9.487729.
