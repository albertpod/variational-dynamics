#!/usr/bin/env python3
"""Audit the 3D MuJoCo 4.2 slung-payload gantry benchmark evidence, media, and deterministic replay."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gantry.evaluate import METHODS, RESULTS_DIR, _forecast_worker, simulate_episode
from experiments.gantry.physics import BENCHMARK_REGIMES


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing gantry evidence file: {path}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_closed_loop_gantry_evidence() -> None:
    meta = json.loads((RESULTS_DIR / "run_metadata.json").read_text())
    episodes = read_csv(RESULTS_DIR / "episodes.csv")
    summary = read_csv(RESULTS_DIR / "summary.csv")
    contrasts = read_csv(RESULTS_DIR / "contrasts.csv")

    assert meta["mujoco_version"].startswith("4."), f"Expected MuJoCo 4.x, got {meta['mujoco_version']}"
    assert len(episodes) == 20 * len(BENCHMARK_REGIMES) * len(METHODS) == 560
    assert {r["comparator"] for r in contrasts} == {
        "structured_ce",
        "structured_raw",
        "static_vmp",
        "mean_field",
        "joint_ekf",
    }
    seeds = sorted({int(r["seed"]) for r in episodes})
    assert seeds == list(range(2000, 2020)), "Evaluation seeds must be 2000..2019 (disjoint from dev)"
    assert meta["media"]["development_seed"] not in seeds, "Showcase media seed must be disjoint from test seeds"

    sum_lookup = {(r["method"], r["regime"]): r for r in summary}
    s_unc = float(sum_lookup[("structured_unc", "ALL")]["success_rate_pct"])
    s_ce = float(sum_lookup[("structured_ce", "ALL")]["success_rate_pct"])
    s_raw = float(sum_lookup[("structured_raw", "ALL")]["success_rate_pct"])
    s_mf = float(sum_lookup[("mean_field", "ALL")]["success_rate_pct"])
    s_st = float(sum_lookup[("static_vmp", "ALL")]["success_rate_pct"])
    s_ora = float(sum_lookup[("oracle", "ALL")]["success_rate_pct"])

    assert s_ora >= 95.0, f"Oracle upper bound should succeed reliably, got {s_ora}%"
    assert s_unc > s_mf + 40.0, f"Structured VMP ({s_unc}%) must clearly beat Mean-Field ({s_mf}%)"
    assert s_unc > s_st + 5.0, f"Hierarchical VMP ({s_unc}%) must beat Static VMP ({s_st}%) under regime shifts"
    assert s_unc > s_raw, f"Linear-response calibrated VMP ({s_unc}%) must outperform uncalibrated raw V_c ({s_raw}%)"
    assert s_unc >= s_ce, f"Uncertainty-aware MPC ({s_unc}%) must match or outperform certainty-equivalent MPC ({s_ce}%)"


def test_multistep_rollout_forecasts() -> None:
    forecasts = read_csv(RESULTS_DIR / "forecasts.csv")
    assert len(forecasts) == 800
    horizons = sorted({int(r["horizon"]) for r in forecasts})
    assert horizons == [1, 5, 10, 25]
    for h in horizons:
        nll_s = float(np.mean([float(r["gaussian_nll"]) for r in forecasts if r["method"] == "structured" and int(r["horizon"]) == h]))
        nll_mf = float(np.mean([float(r["gaussian_nll"]) for r in forecasts if r["method"] == "mean_field" and int(r["horizon"]) == h]))
        cov_s = float(np.mean([float(r["coverage_95"]) for r in forecasts if r["method"] == "structured" and int(r["horizon"]) == h]))
        cov_mf = float(np.mean([float(r["coverage_95"]) for r in forecasts if r["method"] == "mean_field" and int(r["horizon"]) == h]))
        cov_raw = float(np.mean([float(r["coverage_95"]) for r in forecasts if r["method"] == "structured_raw" and int(r["horizon"]) == h]))
        rmse_s = float(np.mean([float(r["config_rmse"]) for r in forecasts if r["method"] == "structured" and int(r["horizon"]) == h]))
        rmse_mf = float(np.mean([float(r["config_rmse"]) for r in forecasts if r["method"] == "mean_field" and int(r["horizon"]) == h]))
        assert nll_s < nll_mf, f"Horizon {h} NLL should beat mean field ({nll_s:.3f} vs {nll_mf:.3f})"
        assert cov_s > cov_mf, f"Horizon {h} coverage should beat mean field ({cov_s:.3f} vs {cov_mf:.3f})"
        assert cov_s > cov_raw, f"Horizon {h} LR coverage should beat raw V_c ({cov_s:.3f} vs {cov_raw:.3f})"
        assert rmse_s < rmse_mf, f"Horizon {h} RMSE should beat mean field ({rmse_s:.4f} vs {rmse_mf:.4f})"


def test_media_and_deterministic_reproduction() -> None:
    expected_vids = (
        "hero_gantry.mp4",
        "regime_heavy.mp4",
        "regime_highgain.mp4",
        "regime_drop.mp4",
        "regime_noise.mp4",
        "cmp_drop_ours.mp4",
        "cmp_drop_static.mp4",
        "cmp_drop_mf.mp4",
        "cmp_fast_ours.mp4",
        "cmp_fast_ce.mp4",
        "cmp_fast_raw.mp4",
        "comparison_adaptation.mp4",
        "comparison_caution.mp4",
    )
    for vid in expected_vids:
        vp = RESULTS_DIR / "media" / vid
        assert vp.exists() and vp.stat().st_size > 20_000, f"Invalid or missing MP4 video: {vp}"
    tele_p = RESULTS_DIR / "media/telemetry_traces.json"
    assert tele_p.exists() and tele_p.stat().st_size > 1_000, "Missing telemetry_traces.json"
    strip = ROOT / "paper/figures/gantry_strip.pdf"
    assert strip.exists() and strip.stat().st_size > 20_000, "Missing paper/figures/gantry_strip.pdf"

    # Deterministic closed-loop replay check against archived episodes.csv
    episodes = read_csv(RESULTS_DIR / "episodes.csv")
    archived = next(
        r for r in episodes if r["regime"] == "midflight_release" and r["method"] == "structured_unc" and int(r["seed"]) == 2000
    )
    replayed, _ = simulate_episode("midflight_release", "structured_unc", 2000, record_trace=False)
    assert abs(float(replayed["tail_error_cm"]) - float(archived["tail_error_cm"])) < 1e-2
    assert abs(float(replayed["final_log_param_error"]) - float(archived["final_log_param_error"])) < 5e-3

    # Deterministic multi-step forecast replay check against archived forecasts.csv
    forecasts = read_csv(RESULTS_DIR / "forecasts.csv")
    replayed_fc = {
        (str(r["method"]), int(r["horizon"])): r
        for r in _forecast_worker(("severe_noise_shift", 3000))
    }
    for h in (1, 5, 10, 25):
        arch_fc = next(
            r
            for r in forecasts
            if r["regime"] == "severe_noise_shift"
            and int(r["seed"]) == 3000
            and r["method"] == "structured"
            and int(r["horizon"]) == h
        )
        rep_fc = replayed_fc[("structured", h)]
        assert abs(float(rep_fc["config_rmse"]) - float(arch_fc["config_rmse"])) < 5e-3
        assert abs(float(rep_fc["coverage_95"]) - float(arch_fc["coverage_95"])) < 2e-2


class GantryEvidenceTests(unittest.TestCase):
    def test_closed_loop_gantry_evidence(self) -> None:
        test_closed_loop_gantry_evidence()

    def test_multistep_rollout_forecasts(self) -> None:
        test_multistep_rollout_forecasts()

    def test_media_and_deterministic_reproduction(self) -> None:
        test_media_and_deterministic_reproduction()


def main() -> None:
    test_closed_loop_gantry_evidence()
    test_multistep_rollout_forecasts()
    test_media_and_deterministic_reproduction()
    print(
        "Gantry benchmark checks passed: 560 episodes, 800 forecast scores, "
        "13 MP4 videos, and deterministic replay verified."
    )


if __name__ == "__main__":
    main()
