# Lean 4 Formalization (`CTransition`)

Machine-checked proofs in **Lean 4** (`leanprover/lean4:v4.37.1`, zero `sorry`, zero external dependencies) for the core propositions in *Structured Variational Message Passing for Online Identification and Uncertainty-Aware Control* by Albert Podusenko and Thijs van de Laar.

## Build & Verify

```bash
cd lean
lake build
```

## Theorem Map (`CTransition.lean`)

| Paper Result | Lean 4 Theorem(s) |
| --- | --- |
| **Lemma 1** (Contraction symmetry, PSD, & quadratic matrix expectations) | `U_isSymm`, `Q_isSymm`, `U_isPSD_factorized`, `Q_isPSD_factorized`, `quad_input_pointwise`, `quad_output_pointwise`, `predictive_cov_interaction` |
| **Proposition 1 & Corollary 1** (Inversion-free Schur closure, rank-$d$ companion $\mathrm{VAR}(p)$, Wishart updates) | `backward_precision_isSymm`, `schur_precision_equivalence`, `var_companion_top_block`, `var_companion_lag_row`, `var_companion_lag_col`, `var_companion_isSymm`, `SecondMoment_isSymm`, `wishart_inv_scale_acc` |
| **Proposition 2** (Exact endpoint-factorization gap & Kronecker specialization) | `mean_field_stationary_iff_joint`, `mean_field_unique_eq_structured`, `factorization_gap_R`, `factorization_gap_eta`, `factorization_gap_kronecker_R`, `factorization_gap_kronecker_eta` |
| **Proposition 3** (Linear-response missing-information calibration & exact Schur recovery) | `linear_response_unique`, `linear_response_recovers_exact_schur`, `linear_response_perturbation` |
| **Proposition 4** (Value-convolved backward control & epistemic action caution) | `value_convolved_zero_noise`, `epistemic_caution_gap`, `epistemic_caution_isSymm`, `epistemic_caution_isPSD`, `epistemic_caution_dominates`, `epistemic_caution_vanishes_at_certainty` |
