# Structured Variational Message Passing for Online Identification and Uncertainty-Aware Control

**Albert Podusenko and Thijs van de Laar** · *[arXiv:2612.43065](https://arxiv.org/abs/2612.43065)*

**[arXiv](https://arxiv.org/abs/2612.43065) · [Project Website](https://albertpod.github.io/variational-dynamics/) · [Paper (PDF)](paper/main.pdf) · [Companion Derivations (PDF)](supplement/derivations.pdf) · [Lean 4 Proofs](lean/CTransition.lean)**

## Revised benchmark

**Structured VMP with the linear-response (LR) policy and joint EKF each landed 80/80 trials without a spill.** The earlier 15 percentage point advantage did not persist. Structured LR had lower mean settling error (0.331 vs 0.390 cm) and log-parameter error. EKF had lower mean peak swing (13.28° vs 14.10°) and lower average forecast errors. The seeds were previously examined. These results do not establish safety or population equivalence.

Read the [revised report](benchmark/REPORT.md) and [reproduction guide](benchmark/README.md). The revision preserves pose at parameter changes, corrects angular damping, revises inference and compares eight methods on 640 trials. Both endpoint choices reached 80/80 with the LR policy. Comparing structured LR with raw mean field changes both endpoint dependence and calibration.

The updated manuscript distinguishes the historical CSVs, figures and videos from the revised results. The original forecasts replayed feedback actions using later observations. Revised forecasts fix commands at issue time.

## Installation and verification

From the repository root with Python 3.11 and Make, run

```sh
python3.11 -m venv .venv-comparisons
.venv-comparisons/bin/python -m pip install "setuptools>=68" wheel
make setup
make test
make check
```

Run `make lean` separately with the pinned Lean toolchain. To regenerate the revised numerical results, run

```sh
make reproduce-foundations
make reproduce-gantry
```

See the [reproducibility guide](docs/REPRODUCIBILITY.md) for prerequisites, outputs and historical figure builds.

## Repository Layout

| Path | Description |
|---|---|
| `ctransition/types.py` | `GaussianMoments`, `GaussianInformation`, `WishartBelief`, `AffineMap`, and SPD linear algebra |
| `ctransition/messages.py` | Analytical four-port structured & mean-field messages, factorization gap, Wishart & average energy |
| `ctransition/calibration.py` | Audited linear-response covariance $V_{\mathrm{LR}} = (I - J)^{-1} V_c$ and sensitivity diagnostics |
| `ctransition/hierarchy.py` | Recursive composition of an upper parameter-evolution node with a lower plant transition node |
| `ctransition/control.py` | Value-convolved backward Gaussian optimality messages with epistemic action curvature $U_{zz,t}(\Omega_t, V_\theta)$ |
| `lean/CTransition.lean` | Selected identities under explicit hypotheses, including conditional block-Gaussian Schur recovery |
| `benchmark/` | Revised simulations, analyses and evidence |
| `experiments/foundations.py` | Revised exact-posterior & multivariate linear-response calibration benchmark (Section 4.1) |
| `experiments/gantry/` | Corrected 3D MuJoCo 4.2 slung-payload gantry simulator, estimators, controller, evaluator, and C++17 studio raytracer |
| `results/` | Archived CSV rows, metadata, telemetry traces, and 3D showcase videos |
| `paper/` | arXiv LaTeX manuscript, Forney-style factor graph, figures, tables, and bibliography |
| `supplement/` | Self-contained step-by-step mathematical derivations (`derivations.tex`) |
| `site/` | Dependency-free static project page template, styles, and interactive viewer |
| `tests/` | Mathematical unit tests and end-to-end evidence/manuscript/website audits |
| `tools/` | Vector SVG/PDF figure generator, static site builder, arXiv bundler, Tectonic wrapper, and cleaner |

---

## Citation

```bibtex
@article{podusenko2026structured,
  title   = {Structured Variational Message Passing for Online Identification
             and Uncertainty-Aware Control},
  author  = {Podusenko, Albert and van de Laar, Thijs},
  journal = {arXiv preprint arXiv:2612.43065},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.43065}
}
```
