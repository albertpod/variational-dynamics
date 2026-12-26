#!/usr/bin/env python3
"""Build the self-contained static project website into `build/site/`."""

from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "site"
OUTPUT = ROOT / "build/site"


def read_summary() -> dict[tuple[str, str], dict[str, str]]:
    path = ROOT / "results/gantry/summary.csv"
    with path.open(newline="") as stream:
        return {(r["method"], r["regime"]): r for r in csv.DictReader(stream)}


def build_table_html(lookup: dict[tuple[str, str], dict[str, str]]) -> dict[str, str]:
    rows_spec = [
        ("structured_unc", "Structured VMP + LR + Epistemic MPC (Ours)", "ours"),
        ("structured_ce", "Structured VMP + LR + Certainty-Equiv. MPC", ""),
        ("structured_raw", "Structured VMP (uncalibrated raw Vc)", ""),
        ("static_vmp", "Static-Parameter Structured VMP", ""),
        ("mean_field", "Endpoint Mean-Field VMP", ""),
        ("joint_ekf", "Joint State–Parameter EKF (11D)", ""),
        ("oracle", "Oracle True Parameters (noisy sensors)", "oracle"),
    ]
    regimes = ["heavy_precision", "fast_high_gain", "midflight_release", "severe_noise_shift"]
    html_rows = []
    for key, label, cls in rows_spec:
        tr_cls = f' class="{cls}"' if cls else ""
        cells = [f"<td>{label}</td>"]
        for rg in regimes:
            r = lookup[(key, rg)]
            cells.append(f"<td>{r['successes']}/20 ({float(r['mean_tail_error_cm']):.1f} cm)</td>")
        ra = lookup[(key, "ALL")]
        cells.append(f"<td>{ra['successes']}/80 ({float(ra['success_rate_pct']):.1f}%)</td>")
        cells.append(f"<td>{float(ra['mean_tail_error_cm']):.2f} cm</td>")
        cells.append(f"<td>{ra['safety_violations']}</td>")
        html_rows.append(f"<tr{tr_cls}>" + "".join(cells) + "</tr>")

    ours = lookup[("structured_unc", "ALL")]
    ce = lookup[("structured_ce", "ALL")]
    raw = lookup[("structured_raw", "ALL")]
    mf = lookup[("mean_field", "ALL")]
    st = lookup[("static_vmp", "ALL")]
    return {
        "<!--TABLE_ROWS-->": "\n              ".join(html_rows),
        "<!--STAT_SUCC_OURS-->": f"{ours['successes']}/80 ({float(ours['success_rate_pct']):.1f}%)",
        "<!--STAT_PCT_OURS-->": f"{float(ours['success_rate_pct']):.1f}%",
        "<!--STAT_VIOL_OURS-->": f"{ours['safety_violations']}",
        "<!--STAT_ERR_OURS-->": f"{float(ours['mean_tail_error_cm']):.2f}",
        "<!--STAT_PCT_MF-->": f"{float(mf['success_rate_pct']):.1f}%",
        "<!--STAT_SUCC_MF-->": f"{mf['successes']}/80 ({float(mf['success_rate_pct']):.1f}%)",
        "<!--STAT_SUCC_CE-->": f"{ce['successes']}/80 ({float(ce['success_rate_pct']):.1f}%)",
        "<!--STAT_VIOL_CE-->": f"{ce['safety_violations']}",
        "<!--STAT_SUCC_RAW-->": f"{raw['successes']}/80 ({float(raw['success_rate_pct']):.1f}%)",
        "<!--STAT_SUCC_STATIC-->": f"{st['successes']}/80 ({float(st['success_rate_pct']):.1f}%)",
    }


def copy_asset(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing required site asset: {src.relative_to(ROOT)}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)

    lookup = read_summary()
    replacements = build_table_html(lookup)

    template = (SOURCE / "index.html").read_text()
    rendered = template
    for token, val in replacements.items():
        rendered = rendered.replace(token, val)

    unexpanded = re.findall(r"<!--[A-Z0-9_]+-->", rendered)
    if unexpanded:
        raise RuntimeError(f"Unexpanded template placeholders in site/index.html: {unexpanded}")
    rendered = re.sub(r"\s*<!--.*?-->", "", rendered)
    (OUTPUT / "index.html").write_text(rendered)

    copy_asset(SOURCE / "styles.css", OUTPUT / "styles.css")
    copy_asset(SOURCE / "favicon.svg", OUTPUT / "favicon.svg")
    copy_asset(SOURCE / "app.js", OUTPUT / "app.js")

    tele_json = (ROOT / "results/gantry/media/telemetry_traces.json").read_text().strip()
    (OUTPUT / "telemetry_data.js").write_text(f"window.GANTRY_TELEMETRY = {tele_json};\n")

    media_dir = ROOT / "results/gantry/media"
    video_names = (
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
    )
    assets: dict[Path, Path] = {
        ROOT / "paper/main.pdf": OUTPUT / "paper.pdf",
        ROOT / "supplement/derivations.pdf": OUTPUT / "supplement.pdf",
        media_dir / "hero_poster.png": OUTPUT / "assets/hero_poster.png",
        ROOT / "paper/figures/factor_graph_architecture.svg": OUTPUT / "assets/factor_graph_architecture.svg",
        ROOT / "paper/figures/foundations_calibration.svg": OUTPUT / "assets/foundations_calibration.svg",
        ROOT / "paper/figures/gantry_results.svg": OUTPUT / "assets/gantry_results.svg",
    }
    for vname in video_names:
        assets[media_dir / vname] = OUTPUT / "assets" / vname

    for src, dst in assets.items():
        copy_asset(src, dst)

    (OUTPUT / ".nojekyll").write_text("")
    print(f"Built static project website at {OUTPUT.relative_to(ROOT)}/ ({len(assets) + 5} files).")


if __name__ == "__main__":
    main()
