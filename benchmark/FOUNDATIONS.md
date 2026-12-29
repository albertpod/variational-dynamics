# Foundations benchmark

Run from the repository root after activating the environment.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B experiments/foundations.py
```

The original training draws and model settings from 2822fc85afa615310640decb9914ce4c8f76ebf9 are preserved. Each fit uses 400 pairs. Scalar input precisions 1, 2, 4, 16 and 64 have 50 replicates each. Vector dimensions 2, 4 and 6 cross precisions 1, 4 and 16 with 20 replicates per cell. Outputs in [results/foundations](results/foundations/) include the eight-step finite-difference sensitivity sweep on the vector point map with largest spectral radius (0.960168). Its reference step is 1e-5.

## Predictive log loss

The pinned vector observed_nll reused training observations. The revised test_nll uses 400 fresh pairs conditional on each same true matrix, with a separate RNG seeded at train_seed + 1,000,000 and shared across methods. The CSV includes both seeds and fitted matrices. The run replayed training and test draws, checked distinct seed sets and no identical train/test pairs per fit, and verified all 720 score pairs using the conditional Gaussian factorization p(ox) p(oy | ox). Maximum absolute discrepancy was 7.11e-15 nats.

For a fitted matrix A and input precision p, the joint covariance S of (oy, ox) has diagonal blocks AAᵀ + 5I/16 and (1 + 1/p)I and upper right block A. With C from the generating matrix, population_nll equals d log(2π) + (log det S + tr(S⁻¹C))/2. This integrates over fresh observations conditional on each fitted and generating matrix. Both scores are plug-in losses in nats per vector pair. Neither averages over parameter uncertainty. Point LR and point conditional share a mean and therefore identical scores.

Mean-field loss minus comparator loss, averaged within each cell and shown as the range over nine cells

| Comparator | Test | Population |
|---|---:|---:|
| Point map | 0.03228 to 1.07576 | 0.02949 to 1.03626 |
| Structured VMP | 0.03228 to 1.07612 | 0.02948 to 1.03629 |

Each comparator had lower loss on 180/180 test sets and 179/180 population comparisons. The finite test draw can change individual rankings. The point population result agrees with the independent audit. These scores measure matrix estimation, so they give no evidence of a predictive advantage from LR itself.

## Convergence and intervals

Structured and mean-field VMP feed parameter covariance back into every sweep. The separate point map starts at the converged structured mean and suppresses parameter covariance in the latent update. Point conditional uses the resulting conditional covariance. Point LR applies linear response to this same point map. Both rows share convergence diagnostics. Grid quadrature uses 20,001 points on [−3.5, 3.5] and equal-tail bounds. Its finite domain and resolution limit accuracy.

Each iterative fit checks an additional sweep at the reported state. Mean change divided by max(1, mean norm) and covariance change divided by covariance Frobenius norm must both be at most 1e-11. Failure within 4,000 updates aborts the run. All passed. This verifies local stationarity without establishing global optimality.

| Method | Max scalar updates | Max vector updates | Scalar coverage | Vector coverage |
|---|---:|---:|---:|---:|
| Point LR | 401 | 297 | 95.2% | 95.84% |
| Point conditional | 401 | 297 | 45.2% | 50.90% |
| Structured VMP | 567 | 417 | 44.0% | 51.12% |
| Mean-field VMP | 525 | 319 | 0.8% | 37.92% |
| Grid quadrature | — | — | 94.4% | — |

Coverage uses nominal 95% intervals. Vector results average the fraction of covered coordinates equally across fits. Compared with the pinned rerun at CSV precision, the largest scalar estimate changes were 0.0070604 structured and 0.0000027 mean field. Structured coverage fell from 111 to 110 of 250. Vector structured relative error changed by at most 0.000030. Other aggregate coverage values were unchanged. Marginal coverage does not establish simultaneous coverage or calibration outside this grid.
