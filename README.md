# Structured Variational Message Passing for Online Identification and Uncertainty-Aware Control

**Albert Podusenko and Thijs van de Laar** · *[arXiv:2612.43065](https://arxiv.org/abs/2612.43065)*

**[arXiv](https://arxiv.org/abs/2612.43065) · [Project Website](https://albertpod.github.io/variational-dynamics/) · [Paper (PDF)](paper/main.pdf) · [Companion Derivations (PDF)](supplement/derivations.pdf) · [Lean 4 Proofs](lean/CTransition.lean)**

This repository provides:
1. **`ctransition/`** — a self-contained, pure-NumPy implementation of multivariate structured variational message passing (VMP) for continuous dynamical transition factors $f(y, x, \theta, W) = \mathcal{N}(y \mid K(\theta)x, W^{-1})$, including audited linear-response covariance calibration, recursive two-level node composition, companion-noise-free $\mathrm{VAR}(p)$ transitions, and value-convolved uncertainty-aware backward control messages;
2. **`lean/`** — a zero-`sorry`, zero-external-dependency **Lean 4** formalization (`lean/CTransition.lean`) machine-checking the paper's core propositions (contraction positive semidefiniteness and quadratic matrix expectations, inversion-free Schur closure and rank-$d$ companion covariance, the exact endpoint-factorization gap and Kronecker specialization, exact block-Gaussian Schur recovery under linear response, and value-convolved epistemic action caution);
3. **`experiments/`** — two self-contained benchmarks:
   - **`experiments/foundations.py`**: exact numerical posterior verification of the endpoint-factorization gap and linear-response 95% interval calibration across dimensions and sensor precisions;
   - **`experiments/gantry/`**: 3D **MuJoCo 4.2** underactuated slung-payload gantry transport comparing composed Structured VMP + linear-response calibration + epistemic MPC against certainty-equivalent MPC, uncalibrated raw-$V_c$ VMP, Static-Parameter VMP, Endpoint Mean-Field VMP, and monolithic 11D Joint State–Parameter EKF across 560 closed-loop trials and 800 multi-step rollout forecasts;
4. **`paper/` & `supplement/`** — the arXiv manuscript and self-contained companion mathematical derivations;
5. **`site/`** — the self-contained project website with seamless `#FFFFFF`-cyclorama 3D H.264 MP4 renders and interactive trajectory scrubbing.

---

## Installation & Quick Start

```sh
# Install pinned dependencies and editable `ctransition` package
make setup

# 1. Run core mathematical & property verification tests (< 1 second, NumPy only)
make test

# 2. Compile the Lean 4 formalization (lean/CTransition.lean, zero sorry)
make lean

# 3. Verify all archived benchmark evidence, deterministic replay, typing, figures, and website
make check

# 4. Build and preview the project website locally at http://localhost:8000
make serve-site
```

To regenerate all experimental data, figures, and 3D MP4 videos from scratch:

```sh
make reproduce
make paper supplement site
```

---

## Repository Layout

| Path | Description |
|---|---|
| `ctransition/types.py` | `GaussianMoments`, `GaussianInformation`, `WishartBelief`, `AffineMap`, and SPD linear algebra |
| `ctransition/messages.py` | Analytical four-port structured & mean-field messages, factorization gap, Wishart & average energy |
| `ctransition/calibration.py` | Audited linear-response covariance $V_{\mathrm{LR}} = (I - J)^{-1} V_c$ and sensitivity diagnostics |
| `ctransition/hierarchy.py` | Recursive composition of an upper parameter-evolution node with a lower plant transition node |
| `ctransition/control.py` | Value-convolved backward Gaussian optimality messages with epistemic action curvature $U_{zz,t}(\Omega_t, V_\theta)$ |
| `lean/CTransition.lean` | Machine-checked Lean 4 proofs of Lemma 1, Propositions 1–4, and Corollary 1 (`0 sorry`) |
| `experiments/foundations.py` | Exact-posterior & multivariate linear-response calibration benchmark (Section 4.1) |
| `experiments/gantry/` | 3D MuJoCo 4.2 slung-payload gantry simulator, estimators, controller, evaluator, and C++17 studio raytracer |
| `results/` | Archived CSV rows, metadata, telemetry traces, and 3D showcase videos |
| `paper/` | arXiv LaTeX manuscript, Forney-style factor graph, figures, tables, and bibliography |
| `supplement/` | Self-contained step-by-step mathematical derivations (`derivations.tex`) |
| `site/` | Dependency-free static project page template, styles, and interactive viewer |
| `tests/` | Mathematical unit tests and end-to-end evidence/manuscript/website audits |
| `tools/` | Vector SVG/PDF figure generator, static site builder, arXiv bundler, Tectonic wrapper, and cleaner |

---

## Why Pure NumPy?

`ctransition/` is intentionally written in plain `float64` NumPy with zero JIT or graph-framework dependencies so every update rule reads 1-to-1 alongside the manuscript equations and [`lean/CTransition.lean`](lean/CTransition.lean). Because the calculus reduces to fixed-size Cholesky solves and small dense contractions—with no dynamic factor-graph scheduler in the loop—even uncompiled single-threaded NumPy executes the full two-level VMP step, online linear-response calibration, and relinearized 30-step backward epistemic controller in `15.5 ms` (`>60 Hz`, `2.5×` faster than the `40 ms` physical tick). For hard real-time embedded robotics (`>1 kHz` control loops), the same fixed-dimension matrix algebra translates directly to **Rust or C++** (`nalgebra` / `faer` / `Eigen`) with zero heap allocation in the control loop.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for environment pins and protocol specifications.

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
