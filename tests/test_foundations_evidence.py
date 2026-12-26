#!/usr/bin/env python3
"""Verify archived Section 4.1 foundational exact-reference and calibration evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/foundations"


def read_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.exists():
        raise AssertionError(f"Missing foundational result file: {path}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_scalar_exact_posteriors() -> None:
    meta = json.loads((RESULTS / "metadata.json").read_text())
    assert meta["scalar_replicates"] >= 50
    assert meta["vector_replicates"] >= 20
    assert 0.0 < meta["max_spectral_radius"] < 1.0

    scalar = read_csv("scalar_exact.csv")
    precisions = sorted({float(r["x_precision"]) for r in scalar})
    assert precisions == [1.0, 2.0, 4.0, 16.0, 64.0]

    for p in precisions:
        sub = [r for r in scalar if float(r["x_precision"]) == p]
        by_m = {
            m: sorted((r for r in sub if r["method"] == m), key=lambda x: int(x["seed"]))
            for m in ("structured_lr", "structured_raw", "structured_vmp", "mean_field", "exact")
        }
        err_lr = np.array([float(r["abs_error"]) for r in by_m["structured_lr"]])
        err_ex = np.array([float(r["abs_error"]) for r in by_m["exact"]])
        err_mf = np.array([float(r["abs_error"]) for r in by_m["mean_field"]])

        assert abs(float(np.mean(err_lr - err_ex))) < 0.004, f"Structured diverges from exact at p={p}"
        if p <= 16.0:
            assert float(np.mean(err_mf - err_lr)) > 0.015, f"Expected structured gain over MF at p={p}"
        cov_raw = float(np.mean([int(r["covered_95"]) for r in by_m["structured_raw"]]))
        cov_lr = float(np.mean([int(r["covered_95"]) for r in by_m["structured_lr"]]))
        assert cov_lr >= 0.90, f"LR scalar coverage too low at p={p}: {cov_lr:.3f}"
        if p <= 4.0:
            assert cov_raw < 0.70, f"Expected raw conditional covariance undercoverage at p={p}: {cov_raw:.3f}"


def test_vector_calibration_and_sensitivity() -> None:
    vector = read_csv("vector_calibration.csv")
    dims = sorted({int(r["dimension"]) for r in vector})
    assert dims == [2, 4, 6]
    for d in dims:
        for p in (1.0, 4.0, 16.0):
            sub = [r for r in vector if int(r["dimension"]) == d and float(r["x_precision"]) == p]
            err_s = float(np.mean([float(r["rel_error"]) for r in sub if r["method"] == "structured_lr"]))
            err_mf = float(np.mean([float(r["rel_error"]) for r in sub if r["method"] == "mean_field"]))
            cov_lr = float(np.mean([float(r["coverage_95"]) for r in sub if r["method"] == "structured_lr"]))
            cov_raw = float(np.mean([float(r["coverage_95"]) for r in sub if r["method"] == "structured_raw"]))
            assert err_s < err_mf, f"Structured vector error not lower than MF at d={d}, p={p}"
            assert cov_lr >= 0.88, f"Vector LR coverage too low at d={d}, p={p}: {cov_lr:.3f}"
            assert cov_lr > cov_raw + 0.10, f"LR did not improve raw coverage at d={d}, p={p}"

    sens = read_csv("lr_sensitivity.csv")
    assert len(sens) >= 6
    max_diff = max(float(r["rel_diff_from_1e5"]) for r in sens)
    assert max_diff < 1e-4, f"Excessive finite-difference step sensitivity: {max_diff:.3e}"


class FoundationsEvidenceTests(unittest.TestCase):
    def test_scalar_exact_posteriors(self) -> None:
        test_scalar_exact_posteriors()

    def test_vector_calibration_and_sensitivity(self) -> None:
        test_vector_calibration_and_sensitivity()


def main() -> None:
    test_scalar_exact_posteriors()
    test_vector_calibration_and_sensitivity()
    print("Foundational exact-reference and linear-response calibration checks passed.")


if __name__ == "__main__":
    main()
