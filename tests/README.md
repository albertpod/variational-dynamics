# Verification Suite

- `test_ctransition_core.py`: Algebraic & Monte Carlo unit tests for every rule in `ctransition/`.
- `test_foundations_evidence.py`: Audits Section 4.1 exact-reference and linear-response calibration rows.
- `test_gantry_evidence.py`: Audits Section 4.2 560-episode MuJoCo 4.2 benchmark, 800 multi-step forecasts, 13 MP4 videos, and deterministic replay.
- `test_paper_and_site.py`: Verifies Lean 4 zero-`sorry` hygiene, BibTeX closure, author/reference hygiene, figure closure, non-destructive cleanup, and static website links/assets.
