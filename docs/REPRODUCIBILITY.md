# Reproducing the revised benchmark

Run from the repository root with Python 3.11 and Make. The default Make interpreter lives in the virtual environment created below. The editable install uses the environment's build tools.

```sh
python3.11 -m venv .venv-comparisons
.venv-comparisons/bin/python -m pip install "setuptools>=68" wheel
make setup
make test
make check
```

The root [direct dependency pins](../requirements-lock.txt) include NumPy 1.26.4 and MuJoCo 4.2.0. See the [benchmark guide](../benchmark/README.md) for the reference environment and individual checks. Run `make lean` separately with Lake and the pinned Lean toolchain. The Python tests alone do not compile the proofs.

## Revised simulations

Reruns replace generated outputs. Preserve a copy before comparing with the distributed results. Use single-threaded BLAS within each worker.

```sh
make reproduce-foundations
make reproduce-gantry
```

The first target runs the scalar and vector studies. The second runs both gantry simulations and checks. Consult the [report](../benchmark/REPORT.md) for numerical tolerances, failures and recovery, paired intervals and sensitivity analyses.

* **Identification.** The scalar comparison separates the point map from covariance-active iteration. The vector study scores fresh pairs and analytic population loss. Calibrating covariance alone leaves point estimates and plug-in predictions unchanged.
* **Control.** Eight methods share 20 previously examined seeds across four regimes. Landing requires mean tip error below 2 cm and mean speed below 4 cm/s over the last 15 ticks, with peak swing at most 40° at control ticks. The stricter analysis checks individual tail ticks and substep swing. LR includes fallback decisions. Compare endpoint choices with LR held fixed.
* **Forecasts.** Commands are fixed at issue time and replayed on a copied plant. Position and angle RMSE pool squared errors separately. Density scores use meters and radians without a cap. Marginal coverage and joint ellipsoid coverage answer different questions. Paired resampling groups all regimes and origins by seed.

## Historical artifacts

The original `results/` CSVs, development-seed 1502 videos and historical graphics in the manuscript and site document the earlier experiment. The original shift could reset the pose, the prediction model mis-scaled angular damping, and the original response omitted feedback. Recorded future commands depended on later observations. Historical forecast plots average mixed-unit configuration RMSEs and the historical likelihood calculation capped extreme scores. The revised protocol changes several factors together, so differences between releases cannot isolate a single cause.

`make figures` builds historical manuscript graphics from archived data. It preserves the original gantry strip so its frames stay aligned with archived telemetry. `make paper supplement` needs the TeX toolchain. `make site` packages the existing media and graphics. These commands are separate from numerical reproduction. The Lean results cover selected identities under stated hypotheses. They do not certify the simulator, controller safety, or empirical calibration.
