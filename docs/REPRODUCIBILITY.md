# Reproducibility Guide

All core inference rules in `ctransition/` depend exclusively on `numpy`. The formal verification package in `lean/` compiles under **Lean 4** (`leanprover/lean4:v4.37.1`) with zero external dependencies. The 3D robotics benchmark uses **`mujoco==4.2.0`** for rigid-body physics, `Pillow` + `clang++` (C++17) + `ffmpeg` for `#FFFFFF`-cyclorama 3D MP4 rendering, `matplotlib` for Computer Modern vector PDF and SVG figures, and `tectonic` (or standard `pdflatex`) for LaTeX compilation.

## 1. Pinned Environment Setup

Exact tested package versions are recorded in `requirements-lock.txt` (`numpy==1.26.4`, `mujoco==4.2.0`, `matplotlib==3.11.2`, `pillow==12.3.0` on Python 3.11):

```sh
python3.11 -m venv .venv-comparisons
make setup
make lean
```

Single-threaded BLAS execution (`VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) is exported automatically by the root `Makefile` and evaluation scripts so small dense matrix operations remain deterministic and free of thread oversubscription across worker processes.

## 2. Automated Verification

Run the complete unit, benchmark-evidence, deterministic-replay, packaging/typing, Lean-hygiene, and website test suite (`14` `unittest` / `pytest` cases):

```sh
make check
```

Or run only the fast core mathematical unit tests (`< 1 s`, NumPy only):

```sh
make test
```

## 3. End-to-End Benchmark & Manuscript Reproduction

Every CSV table, vector figure, LaTeX summary table, and 3D MP4 video is generated deterministically from fixed seeds:

```sh
# Section 4.1: scalar exact quadrature & multivariate linear-response calibration (~13 s)
make reproduce-foundations

# Section 4.2: 560 MuJoCo 4.2 episodes, 800 forecasts, & 13 3D PBR MP4 videos (~8 min on 6-8 CPU workers)
make reproduce-gantry WORKERS=8

# Vector PDF/SVG figures, LaTeX manuscript, companion derivations, and static website (~15 s)
make figures paper supplement site
```

## 4. Benchmark Protocols & Disjoint Seed Separation

1. **Lean 4 Formal Verification (`lean/CTransition.lean`)**:
   - 27 machine-checked theorems (`0 sorry`, verified via `lake --dir lean build`) covering contraction symmetry and positive semidefiniteness, quadratic matrix expectations, inversion-free Schur closure, companion-noise-free $\mathrm{VAR}(p)$, the exact endpoint-factorization gap and Kronecker reshape identities, block-Gaussian Schur recovery under linear response, and value-convolved epistemic control curvature.

2. **Section 4.1 — Foundational Verification (`experiments/foundations.py`)**:
   - Scalar exact-quadrature comparison: 50 paired replicates $\times$ 5 input precisions $\tau_x \in \{1, 2, 4, 16, 64\}$, $N = 400$ transitions (`results/foundations/scalar_exact.csv`).
   - Multivariate matrix transitions & linear-response calibration: 20 paired replicates $\times$ dimensions $d \in \{2, 4, 6\}$ $\times$ precisions $\tau_x \in \{1, 4, 16\}$, plus central-difference step sensitivity sweep (`1e-3` to `1e-7`) on the highest-$\rho(J)$ fit (`results/foundations/vector_calibration.csv`, `lr_sensitivity.csv`).

3. **Section 4.2 — 3D MuJoCo 4.2 Underactuated Slung-Payload Gantry (`experiments/gantry/evaluate.py`)**:
   - **Closed-loop evaluation**: 4 physical regimes (`heavy_precision`, `fast_high_gain`, `midflight_release`, `severe_noise_shift`) $\times$ 20 disjoint test seeds (`2000..2019`) $\times$ 7 matched online methods (`oracle`, `structured_unc`, `structured_ce`, `structured_raw`, `static_vmp`, `mean_field`, `joint_ekf`) = 560 episodes (`results/gantry/episodes.csv`, `summary.csv`, `contrasts.csv`).
   - **Multi-step rollout forecasting**: 4 regimes $\times$ 10 disjoint trajectory seeds (`3000..3009`) $\times$ 5 online estimators $\times$ 4 horizons $H \in \{1, 5, 10, 25\}$ steps = 800 forecast evaluations across non-straddling pre- and post-shift origins (`25, 45, 95, 130`; `results/gantry/forecasts.csv`).
   - **3D showcase videos**: Rendered via `experiments/gantry/raytrace_gantry.cpp` on a `#FFFFFF` cyclorama from disclosed development seed `1502` (strictly disjoint from all test statistics), saved to `results/gantry/media/` with metadata in `provenance.json`.
