#!/usr/bin/env python3
"""Generate Computer Modern vector figures (PDF/SVG) and LaTeX tables from archived results.

Figures are rendered at 1:1 print width (6.8 in) with Computer Modern math fonts
so equations and axis labels match the 10 pt LaTeX manuscript without optical
rescaling distortion:
  - paper/figures/factor_graph_architecture.{pdf,svg}
  - paper/figures/foundations_calibration.{pdf,svg}
  - paper/figures/gantry_strip.pdf
  - paper/figures/gantry_results.{pdf,svg}
  - paper/tables/gantry_results.tex
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-ctransition")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FOUNDATIONS_DIR = ROOT / "results/foundations"
GANTRY_DIR = ROOT / "results/gantry"
FIGURES_DIR = ROOT / "paper/figures"
TABLES_DIR = ROOT / "paper/tables"

# Cohesive editorial color system
C_OURS = "#0B559F"
C_CE = "#1F8A8A"
C_RAW = "#C97A10"
C_STATIC = "#526478"
C_EKF = "#6D4C7D"
C_MF = "#C43B2B"
C_EXACT = "#1E293B"
C_NOM = "#1B7F5C"
C_SPINE = "#334155"
C_GRID = "#E6ECF2"
C_MUTED = "#64748B"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["CMU Serif", "STIXGeneral", "DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "axes.edgecolor": C_SPINE,
            "axes.linewidth": 0.75,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.3,
            "axes.titleweight": "normal",
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.color": C_SPINE,
            "ytick.color": C_SPINE,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 7.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def style_axis(ax: plt.Axes, *, ygrid: bool = True, xgrid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    if ygrid:
        ax.yaxis.grid(True, color=C_GRID, linewidth=0.6, zorder=0)
    if xgrid:
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.18, y: float = 1.09) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        fontfamily="sans-serif",
        color="#0F172A",
        va="bottom",
        ha="left",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def mean_ci(values: Sequence[float], seed: int = 2026) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) else 0.0
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(4000, len(arr)))
    boots = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def save_both(fig: plt.Figure, stem: str, *, also_svg: bool = True) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04, dpi=350)
    if also_svg:
        fig.savefig(FIGURES_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ==============================================================================
# Figure 1: Monochrome Forney-Style Factor Graph
# ==============================================================================
def make_architecture_figure() -> None:
    """Render monochrome Computer Modern Forney-style factor graph (Figure 1)."""
    fig, ax = plt.subplots(figsize=(6.8, 2.92))
    ax.set_xlim(-0.45, 17.25)
    ax.set_ylim(-0.22, 7.12)
    ax.set_aspect("equal")
    ax.axis("off")

    def node_box(cx: float, cy: float, label: str, s: float = 0.62, fontsize: float = 10.5) -> None:
        rect = Rectangle(
            (cx - s / 2, cy - s / 2),
            s,
            s,
            facecolor="#FFFFFF",
            edgecolor="#000000",
            linewidth=0.95,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fontsize, color="#000000", zorder=5)

    def dashed_box(x0: float, y0: float, w: float, h: float, subtitle: str) -> None:
        rect = Rectangle(
            (x0, y0),
            w,
            h,
            facecolor="none",
            edgecolor="#000000",
            linewidth=0.82,
            linestyle=(0, (4.2, 2.8)),
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + w / 2,
            y0 - 0.30,
            subtitle,
            ha="center",
            va="top",
            fontsize=8.7,
            fontstyle="italic",
            color="#1E293B",
        )

    def wire(x1: float, y1: float, x2: float, y2: float, *, arrow: bool = True, lw: float = 0.9, col: str = "#000000", scale: float = 8.5) -> None:
        if arrow:
            arr = FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=scale,
                linewidth=lw,
                color=col,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=3,
            )
            ax.add_patch(arr)
        else:
            ax.plot([x1, x2], [y1, y2], color=col, linewidth=lw, zorder=3)

    # Panel headers (left-aligned after fixed gap so tags never overlap titles)
    ax.text(-0.30, 6.72, "a", ha="left", va="baseline", fontsize=10.5, fontweight="bold", fontfamily="sans-serif", color="#000000")
    ax.text(0.22, 6.72, "Four-port continuous transition node", ha="left", va="baseline", fontsize=9.1, color="#000000")

    ax.text(7.08, 6.72, "b", ha="left", va="baseline", fontsize=10.5, fontweight="bold", fontfamily="sans-serif", color="#000000")
    ax.text(7.60, 6.72, "Recursive two-level composition with state and action edges", ha="left", va="baseline", fontsize=9.1, color="#000000")

    # Subtle vertical separator
    ax.plot([6.75, 6.75], [0.10, 6.88], color="#D6DCE5", linewidth=0.75, zorder=1)

    # ---------------- Panel a: 4-port node ----------------
    # Atomic boxes: K at (2.55, 4.35), x at (2.55, 2.95), N at (4.15, 2.95)
    s_a = 0.64
    r_a = s_a / 2
    dashed_box(1.85, 2.35, 3.00, 2.65, "continuous transition")
    node_box(2.55, 4.35, r"$K$", s=s_a, fontsize=11.0)
    node_box(2.55, 2.95, r"$\times$", s=s_a, fontsize=11.0)
    node_box(4.15, 2.95, r"$\mathcal{N}$", s=s_a, fontsize=10.8)

    # Generative half-edges & internal wires
    wire(2.55, 5.75, 2.55, 4.35 + r_a)
    ax.text(2.55, 5.90, r"$\theta$", ha="center", va="bottom", fontsize=10.8)
    wire(2.55, 4.35 - r_a, 2.55, 2.95 + r_a)

    wire(4.15, 5.75, 4.15, 2.95 + r_a)
    ax.text(4.15, 5.90, r"$W$", ha="center", va="bottom", fontsize=10.8)

    wire(0.55, 2.95, 2.55 - r_a, 2.95)
    ax.text(0.40, 2.95, r"$x$", ha="right", va="center", fontsize=10.8)
    wire(2.55 + r_a, 2.95, 4.15 - r_a, 2.95)

    wire(4.15 + r_a, 2.95, 6.15, 2.95)
    ax.text(6.30, 2.95, r"$y$", ha="left", va="center", fontsize=10.8)

    # Parallel VMP message arrows outside dashed box
    wire(0.75, 2.63, 1.48, 2.63, lw=0.72, col="#334155", scale=7.0)
    ax.text(1.11, 2.49, r"$\mu_x$", ha="center", va="top", fontsize=9.2, color="#1E293B")
    wire(1.48, 3.27, 0.75, 3.27, lw=0.72, col="#334155", scale=7.0)
    ax.text(1.11, 3.39, r"$\nu_x$", ha="center", va="bottom", fontsize=9.2, color="#1E293B")

    wire(5.22, 3.27, 5.95, 3.27, lw=0.72, col="#334155", scale=7.0)
    ax.text(5.59, 3.39, r"$\nu_y$", ha="center", va="bottom", fontsize=9.2, color="#1E293B")
    wire(5.95, 2.63, 5.22, 2.63, lw=0.72, col="#334155", scale=7.0)
    ax.text(5.59, 2.49, r"$\mu_y$", ha="center", va="top", fontsize=9.2, color="#1E293B")

    wire(2.26, 5.12, 2.26, 5.66, lw=0.72, col="#334155", scale=7.0)
    ax.text(2.12, 5.38, r"$\nu_\theta$", ha="right", va="center", fontsize=9.2, color="#1E293B")
    wire(4.44, 5.12, 4.44, 5.66, lw=0.72, col="#334155", scale=7.0)
    ax.text(4.58, 5.38, r"$\nu_W$", ha="left", va="center", fontsize=9.2, color="#1E293B")

    # Factorization equations beneath Panel a
    ax.text(3.35, 1.18, r"Structured:   $q(y,x)\,q(\theta)\,q(W)$", ha="center", va="center", fontsize=8.9, color="#0F172A")
    ax.text(3.35, 0.72, r"Mean field:   $q(y)\,q(x)\,q(\theta)\,q(W)$", ha="center", va="center", fontsize=8.9, color="#475569")

    # ---------------- Panel b: Two-level recursive composition ----------------
    s_b = 0.56
    r_b = s_b / 2

    # Upper composite: parameter transition
    dashed_box(8.55, 3.62, 2.75, 2.10, "parameter transition")
    node_box(9.22, 5.14, r"$K_\theta$", s=s_b, fontsize=9.8)
    node_box(9.22, 4.06, r"$\times$", s=s_b, fontsize=10.4)
    node_box(10.62, 4.06, r"$\mathcal{N}$", s=s_b, fontsize=10.0)

    wire(9.22, 6.08, 9.22, 5.14 + r_b)
    ax.text(9.22, 6.16, r"$b$", ha="center", va="bottom", fontsize=10.0)
    wire(9.22, 5.14 - r_b, 9.22, 4.06 + r_b)

    wire(10.62, 6.08, 10.62, 4.06 + r_b)
    ax.text(10.62, 6.16, r"$W_\theta$", ha="center", va="bottom", fontsize=10.0)

    wire(7.42, 4.06, 9.22 - r_b, 4.06)
    ax.text(7.96, 4.24, r"$\theta_{t-1}$", ha="center", va="bottom", fontsize=10.0)
    wire(9.22 + r_b, 4.06, 10.62 - r_b, 4.06)

    # External shared equality node (=) at x=12.18 above lower K_s
    node_box(12.18, 4.06, r"$=$", s=s_b, fontsize=10.4)
    wire(10.62 + r_b, 4.06, 12.18 - r_b, 4.06)
    wire(12.18 + r_b, 4.06, 13.55, 4.06)
    ax.text(12.98, 4.24, r"$\theta_t$", ha="center", va="bottom", fontsize=10.0)
    ax.text(13.85, 4.06, r"$\cdots$", ha="center", va="center", fontsize=10.5)

    # Straight vertical coupling wire from (=) into lower K_s
    wire(12.18, 4.06 - r_b, 12.18, 2.38 + r_b)

    # Lower composite: state transition
    dashed_box(11.52, 0.86, 2.75, 2.10, "state transition")
    node_box(12.18, 2.38, r"$K_s$", s=s_b, fontsize=9.8)
    node_box(12.18, 1.30, r"$\times$", s=s_b, fontsize=10.4)
    node_box(13.58, 1.30, r"$\mathcal{N}$", s=s_b, fontsize=10.0)

    wire(12.18, 2.38 - r_b, 12.18, 1.30 + r_b)
    wire(13.58, 3.36, 13.58, 1.30 + r_b)
    ax.text(13.58, 3.44, r"$W_s$", ha="center", va="bottom", fontsize=10.0)
    wire(12.18 + r_b, 1.30, 13.58 - r_b, 1.30)

    # Deterministic regressor factor phi(s_t, u_t) & separate action factor psi_u
    node_box(10.35, 1.30, r"$\varphi$", s=s_b, fontsize=10.4)
    wire(8.85, 1.30, 10.35 - r_b, 1.30)
    ax.text(9.45, 1.48, r"$s_t$", ha="center", va="bottom", fontsize=10.0)

    node_box(10.35, 0.20, r"$\psi_u$", s=s_b, fontsize=9.6)
    wire(10.35, 0.20 + r_b, 10.35, 1.30 - r_b)
    ax.text(10.56, 0.73, r"$u_t$", ha="left", va="center", fontsize=9.8)

    wire(10.35 + r_b, 1.30, 12.18 - r_b, 1.30)
    ax.text(11.15, 1.48, r"$r_t$", ha="center", va="bottom", fontsize=10.0)

    # Output equality node (=) branching to s_{t+1} and goal/observation factor psi_s
    node_box(15.05, 1.30, r"$=$", s=s_b, fontsize=10.4)
    wire(13.58 + r_b, 1.30, 15.05 - r_b, 1.30)
    wire(15.05 + r_b, 1.30, 16.45, 1.30)
    ax.text(15.90, 1.50, r"$s_{t+1}$", ha="center", va="bottom", fontsize=10.0)
    ax.text(16.75, 1.30, r"$\cdots$", ha="center", va="center", fontsize=10.5)

    node_box(15.05, 0.20, r"$\psi_s$", s=s_b, fontsize=9.6)
    wire(15.05, 1.30 - r_b, 15.05, 0.20 + r_b)

    save_both(fig, "factor_graph_architecture", also_svg=True)


# ==============================================================================
# Figure 2: Foundational Exact Quadrature & Linear-Response Calibration
# ==============================================================================
def make_foundations_figure() -> None:
    """Render 3-panel Section 4.1 verification figure (Figure 2)."""
    scalar = read_csv(FOUNDATIONS_DIR / "scalar_exact.csv")
    vector = read_csv(FOUNDATIONS_DIR / "vector_calibration.csv")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.8, 2.45))
    fig.subplots_adjust(wspace=0.41)

    # -------- Panel a: Scalar exact posterior vs endpoint mean field --------
    style_axis(ax_a)
    panel_tag(ax_a, "a", x=-0.24)
    precs = [1.0, 2.0, 4.0, 16.0, 64.0]
    xs = np.arange(len(precs), dtype=np.float64)

    for m_key, col, ls, lw, lbl in (
        ("mean_field", C_MF, "-", 1.65, "Endpoint mean field"),
        ("structured_lr", C_OURS, "-", 1.75, "Structured VMP (Ours)"),
        ("exact", C_EXACT, "--", 1.15, "Exact quadrature"),
    ):
        means, los, his = [], [], []
        for i, p in enumerate(precs):
            vals = [float(r["abs_error"]) for r in scalar if float(r["x_precision"]) == p and r["method"] == m_key]
            m, lo, hi = mean_ci(vals, seed=100 + i)
            means.append(m)
            los.append(lo)
            his.append(hi)
        if m_key != "exact":
            ax_a.fill_between(xs, los, his, color=col, alpha=0.14, linewidth=0, zorder=2)
        if m_key == "structured_lr":
            ax_a.plot(
                xs,
                means,
                color=col,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=4.6,
                markerfacecolor="#FFFFFF",
                markeredgecolor=col,
                markeredgewidth=1.4,
                label=lbl,
                zorder=4,
            )
        elif m_key == "exact":
            ax_a.plot(
                xs,
                means,
                color=col,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=1.9,
                markerfacecolor=col,
                markeredgecolor=col,
                label=lbl,
                zorder=5,
            )
        else:
            ax_a.plot(
                xs,
                means,
                color=col,
                linestyle=ls,
                linewidth=lw,
                marker="s",
                markersize=3.8,
                label=lbl,
                zorder=3,
            )

    # Direct gap annotation in completely open white region above tau_x in {1, 2}
    ax_a.annotate(
        "overlays exact\n" + r"($\leq 2.1\times 10^{-4}$)",
        xy=(1.0, 0.034),
        xytext=(0.22, 0.078),
        fontsize=6.8,
        color=C_OURS,
        arrowprops={"arrowstyle": "->", "color": C_OURS, "lw": 0.7, "shrinkA": 2, "shrinkB": 3},
    )
    ax_a.set_title("Exact posterior vs. factorization")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([str(int(p)) for p in precs])
    ax_a.set_xlabel(r"Input sensor precision $\tau_x$")
    ax_a.set_ylabel(r"Mean absolute error $|\hat{a} - a^\star|$")
    ax_a.set_ylim(0.0, 0.25)
    ax_a.legend(loc="upper right", handlelength=1.6, borderpad=0.1, labelspacing=0.25)

    # -------- Panel b: Multivariate identification across dimensions --------
    style_axis(ax_b)
    panel_tag(ax_b, "b", x=-0.24)
    dims = [2, 4, 6]
    xb = np.arange(len(dims), dtype=np.float64)
    bw = 0.30

    s_means, mf_means = [], []
    for di, d in enumerate(dims):
        for m_key, col, off, lbl in (
            ("structured_lr", C_OURS, -bw / 2 - 0.02, "Structured VMP" if di == 0 else None),
            ("mean_field", C_MF, bw / 2 + 0.02, "Mean-field VMP" if di == 0 else None),
        ):
            vals = [
                float(r["rel_error"])
                for r in vector
                if int(r["dimension"]) == d and float(r["x_precision"]) == 1.0 and r["method"] == m_key
            ]
            m, lo, hi = mean_ci(vals, seed=200 + di)
            if m_key == "structured_lr":
                s_means.append(m)
            else:
                mf_means.append(m)
            ax_b.bar(
                xb[di] + off,
                m,
                width=bw,
                color=col,
                edgecolor="none",
                alpha=0.93,
                label=lbl,
                zorder=3,
            )
            ax_b.errorbar(
                xb[di] + off,
                m,
                yerr=[[m - lo], [hi - m]],
                fmt="none",
                ecolor="#0F172A",
                elinewidth=0.9,
                capsize=2.2,
                capthick=0.9,
                zorder=4,
            )

    for di, (sm, mfm) in enumerate(zip(s_means, mf_means)):
        ratio = mfm / max(sm, 1e-9)
        ax_b.text(
            xb[di] - 0.025,
            sm + 0.028,
            rf"${ratio:.1f}\!\times$",
            ha="right",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=C_OURS,
        )

    ax_b.set_title(r"Multivariate dynamics ($\tau_x = 1$)")
    ax_b.set_xlim(-0.56, 2.48)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"$d={d}$\n({d*d}p)" for d in dims])
    ax_b.set_xlabel("State dimension (parameters)")
    ax_b.set_ylabel(r"Relative error $\|\hat{A}-A^\star\|_F / \|A^\star\|_F$")
    ax_b.set_ylim(0.0, 0.72)
    ax_b.legend(loc="upper left", handlelength=1.1, borderpad=0.1, labelspacing=0.25)

    # -------- Panel c: Linear-response 95% interval calibration --------
    style_axis(ax_c)
    panel_tag(ax_c, "c", x=-0.24)
    v_precs = [1.0, 4.0, 16.0]
    xc = np.arange(len(v_precs), dtype=np.float64)

    # Nominal 95% band (finite-sample 95% binomial sampling corridor around 95%)
    ax_c.axhspan(91.5, 98.0, color="#DDF3EA", alpha=0.85, zorder=1)
    ax_c.axhline(95.0, color=C_NOM, linestyle="--", linewidth=1.0, zorder=2)
    ax_c.text(2.04, 91.0, "Nominal 95%", ha="right", va="top", fontsize=7.0, color=C_NOM)

    for m_key, col, mk, lbl in (
        ("structured_lr", C_OURS, "o", r"Linear-response $V_{\mathrm{LR}}$"),
        ("structured_raw", C_RAW, "D", r"Raw conditional $V_c$"),
        ("mean_field", C_MF, "s", "Endpoint mean field"),
    ):
        means, los, his = [], [], []
        for i, p in enumerate(v_precs):
            vals = [
                float(r["coverage_95"]) * 100.0
                for r in vector
                if int(r["dimension"]) == 4 and float(r["x_precision"]) == p and r["method"] == m_key
            ]
            m, lo, hi = mean_ci(vals, seed=300 + i)
            means.append(m)
            los.append(lo)
            his.append(hi)
        ax_c.errorbar(
            xc,
            means,
            yerr=[np.asarray(means) - np.asarray(los), np.asarray(his) - np.asarray(means)],
            color=col,
            marker=mk,
            markersize=4.1,
            linewidth=1.65,
            elinewidth=0.95,
            capsize=2.2,
            label=lbl,
            zorder=4,
        )

    ax_c.set_title(r"95% interval calibration ($d = 4$)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([rf"$\tau_x={int(p)}$" for p in v_precs])
    ax_c.set_xlabel("Input sensor precision")
    ax_c.set_ylabel("Empirical 95% coverage (%)")
    ax_c.set_ylim(15.0, 103.0)
    ax_c.set_yticks([25, 50, 75, 95])
    ax_c.legend(loc="lower right", handlelength=1.5, borderpad=0.1, labelspacing=0.24)

    save_both(fig, "foundations_calibration", also_svg=True)


# ==============================================================================
# Figure 3: Two-Tier 3D Close-Up + Synchronized Bayesian Posterior Composite
# ==============================================================================
def _render_tight_gantry_keyframes() -> tuple[list[np.ndarray], list[float]]:
    """Raytrace 4 high-DPI action-focused close-ups of seed 1502 midflight_release."""
    from experiments.gantry.evaluate import simulate_episode
    from experiments.gantry.physics import BENCHMARK_REGIMES
    from experiments.gantry.render3d import _compute_ballast_trajectory, ensure_raytracer

    reg = BENCHMARK_REGIMES["midflight_release"]
    _, trace = simulate_episode("midflight_release", "structured_unc", 1502, record_trace=True)
    key_steps = [12, 79, 137, len(trace) - 1]  # 0.5 s, 3.2 s, 5.5 s, 9.0 s

    bin_path = ensure_raytracer()
    dx, dy, dz, ring = _compute_ballast_trajectory(trace, reg.shift_step)
    w_full, h_full = 960, 640

    # Tight crop window covering carriage, gimbal, falling ballast, and landing pad
    cx0, cy0, cx1, cy1 = 230, 52, 790, 488

    crops: list[np.ndarray] = []
    times: list[float] = []
    for k_idx in key_steps:
        sub_n = k_idx + 1
        lines = [
            f"{w_full} {h_full} 4 {reg.goal_xy[0]:.5f} {reg.goal_xy[1]:.5f} "
            f"0.0431 0.3333 0.6235 0.9400 0.3600 0.0800 0.0 {sub_n} {max(1, k_idx)}"
        ]
        for i in range(sub_n):
            r = trace[i]
            released = int(reg.shift_step is not None and i >= reg.shift_step)
            lines.append(
                f"{r['cart_x']:.5f} {r['cart_y']:.5f} {r['cart_z']:.5f} "
                f"{r['pay_x']:.5f} {r['pay_y']:.5f} {r['pay_z']:.5f} "
                f"{r['tip_err']:.5f} {r['swing_deg']:.3f} {r['param_unc']:.4f} "
                f"1 {dx[i]:.5f} {dy[i]:.5f} {dz[i]:.5f} "
                f"{released} {ring[i]:.4f} 0"
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sp = tmp / "sp.txt"
            rp = tmp / "rp.rgb"
            sp.write_text("\n".join(lines) + "\n")
            subprocess.run([str(bin_path), str(sp), str(rp)], check=True)
            raw = rp.read_bytes()
        frame_bytes = w_full * h_full * 3
        arr = np.frombuffer(raw[-frame_bytes:], dtype=np.uint8).reshape((h_full, w_full, 3))
        cropped = arr[cy0:cy1, cx0:cx1]
        crops.append(cropped)
        times.append((k_idx + 1) * 0.04)
    return crops, times


def make_gantry_hero_figure() -> None:
    """Build two-tier Figure 3: four 3D keyframes and synchronized posterior/error traces."""
    tele = json.loads((GANTRY_DIR / "media/telemetry_traces.json").read_text())["adaptation"]
    crops, key_times = _render_tight_gantry_keyframes()

    # Clean up legacy raster gantry_strip.png if present
    old_png = FIGURES_DIR / "gantry_strip.png"
    if old_png.exists():
        old_png.unlink()

    fig = plt.figure(figsize=(6.8, 3.92))
    gs = gridspec.GridSpec(
        2,
        1,
        height_ratios=[1.05, 1.0],
        hspace=0.30,
        figure=fig,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.07)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.30)

    stage_titles = [
        r"1. Cautious start ($0.5\,\mathrm{s}$)",
        r"2. Mass release ($3.2\,\mathrm{s}$)",
        r"3. Re-ID & braking ($5.5\,\mathrm{s}$)",
        r"4. Deadbeat rest ($9.0\,\mathrm{s}$)",
    ]
    for idx in range(4):
        ax_img = fig.add_subplot(gs_top[0, idx])
        ax_img.imshow(crops[idx], interpolation="lanczos")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.65)
        ax_img.set_title(stage_titles[idx], fontsize=8.3, pad=4.0, color="#0F172A")
        if idx == 0:
            panel_tag(ax_img, "a", x=-0.08, y=1.10)

    # -------- Bottom-left (b): Online Payload Mass Posterior m_p(t) --------
    ax_m = fig.add_subplot(gs_bot[0, 0])
    style_axis(ax_m)
    panel_tag(ax_m, "b", x=-0.16, y=1.06)

    t = np.asarray(tele["ours"]["t"], dtype=np.float64)
    true_mp = np.asarray(tele["ours"]["true_mp"], dtype=np.float64)
    ours_mp = np.asarray(tele["ours"]["est_mp"], dtype=np.float64)
    ours_lo = np.asarray(tele["ours"]["est_mp_lo"], dtype=np.float64)
    ours_hi = np.minimum(np.asarray(tele["ours"]["est_mp_hi"], dtype=np.float64), 3.30)
    stat_mp = np.asarray(tele["static"]["est_mp"], dtype=np.float64)
    mf_mp = np.asarray(tele["mf"]["est_mp"], dtype=np.float64)

    ax_m.axvline(3.0, color=C_RAW, linestyle=":", linewidth=1.05, zorder=3)
    # Placed strictly left of t=3.0 above y=2.15 where zero data lines exist
    ax_m.text(
        2.86,
        2.96,
        "Release ($3.0\\,\\mathrm{s}$)",
        fontsize=6.9,
        color=C_RAW,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88},
        zorder=6,
    )

    (h_true,) = ax_m.plot(t, true_mp, color=C_EXACT, linestyle="--", linewidth=1.2, zorder=4)
    ax_m.fill_between(t, ours_lo, ours_hi, color=C_OURS, alpha=0.16, linewidth=0, zorder=2)
    (h_ours,) = ax_m.plot(t, ours_mp, color=C_OURS, linewidth=1.75, zorder=5)
    (h_stat,) = ax_m.plot(t, stat_mp, color=C_STATIC, linestyle="-.", linewidth=1.25, zorder=3)
    (h_mf,) = ax_m.plot(t, mf_mp, color=C_MF, linestyle=":", linewidth=1.4, zorder=3)

    for kt in key_times:
        ax_m.plot(kt, np.interp(kt, t, ours_mp), marker="o", markersize=3.2, color=C_OURS, zorder=6)

    # Clean direct note in empty [5.35, 8.9] x [1.3, 2.9] white region
    ax_m.annotate(
        "mean field diverges\n" + r"($>4.5\,\mathrm{kg}$)",
        xy=(4.98, 2.98),
        xytext=(5.35, 2.28),
        fontsize=6.8,
        color=C_MF,
        arrowprops={"arrowstyle": "->", "color": C_MF, "lw": 0.68, "shrinkA": 2, "shrinkB": 2},
    )

    ax_m.set_title("Online payload-mass belief $q(m_{p,t})$")
    ax_m.set_xlabel("Time $t$ (s)")
    ax_m.set_ylabel("Payload mass $m_p$ (kg)")
    ax_m.set_xlim(0.0, 9.0)
    ax_m.set_ylim(0.0, 3.12)

    # -------- Bottom-right (c): Closed-Loop 3D Payload-Tip Error (cm) --------
    ax_e = fig.add_subplot(gs_bot[0, 1])
    style_axis(ax_e)
    panel_tag(ax_e, "c", x=-0.16, y=1.06)

    ours_err = np.asarray(tele["ours"]["err_cm"], dtype=np.float64)
    stat_err = np.asarray(tele["static"]["err_cm"], dtype=np.float64)
    mf_err = np.asarray(tele["mf"]["err_cm"], dtype=np.float64)

    ax_e.axhspan(0.0, 2.0, color="#DDF3EA", alpha=0.92, zorder=1)
    (h_targ,) = ax_e.plot([0.0, 9.0], [2.0, 2.0], color=C_NOM, linestyle="--", linewidth=0.9, zorder=2)
    ax_e.axvline(3.0, color=C_RAW, linestyle=":", linewidth=1.05, zorder=2)
    # Placed strictly in empty [1.2, 2.9] x [45, 125] region (max curve there is 38.9 cm)
    ax_e.text(
        2.86,
        121.0,
        "Release ($3.0\\,\\mathrm{s}$)",
        fontsize=6.9,
        color=C_RAW,
        ha="right",
        va="top",
        zorder=5,
    )

    ax_e.plot(t, mf_err, color=C_MF, linestyle=":", linewidth=1.45, zorder=3)
    ax_e.plot(t, stat_err, color=C_STATIC, linestyle="-.", linewidth=1.25, zorder=4)
    ax_e.plot(t, ours_err, color=C_OURS, linewidth=1.75, zorder=5)

    ax_e.set_title("Closed-loop 3D payload-tip error")
    ax_e.set_xlabel("Time $t$ (s)")
    ax_e.set_ylabel("Horizontal tip error (cm)")
    ax_e.set_xlim(0.0, 9.0)
    ax_e.set_ylim(0.0, 128.0)

    # Shared horizontal legend beneath Panels b and c
    fig.legend(
        [h_ours, h_stat, h_mf, h_true, h_targ],
        [
            "Structured + LR (Ours, 95% CI)",
            "Static-param. VMP",
            "Endpoint mean field",
            r"True mass $m_p^\star(t)$",
            r"$<2.0\,\mathrm{cm}$ target",
        ],
        loc="lower center",
        bbox_to_anchor=(0.50, -0.055),
        ncol=5,
        fontsize=7.1,
        handlelength=1.55,
        columnspacing=0.95,
    )

    save_both(fig, "gantry_strip", also_svg=False)


# ==============================================================================
# Figure 4 & Table 1: 560-Episode Benchmark & 800 Multi-Step Rollout Forecasts
# ==============================================================================
def make_gantry_figures_and_table() -> None:
    """Build Section 4.2 3-panel results figure (Figure 4) + LaTeX summary table."""
    summary = read_csv(GANTRY_DIR / "summary.csv")
    forecasts = read_csv(GANTRY_DIR / "forecasts.csv")
    lookup_sum = {(r["method"], r["regime"]): r for r in summary}

    fig = plt.figure(figsize=(6.8, 2.60))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.0, 1.0], wspace=0.43, figure=fig)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # -------- Panel a: Closed-Loop Success & Safety (80 trials per method) --------
    style_axis(ax_a, ygrid=False, xgrid=True)
    panel_tag(ax_a, "a", x=-0.46)

    ordered_methods = [
        ("structured_unc", "Structured + LR + Unc.", C_OURS),
        ("structured_ce", "Structured + LR (CE)", C_CE),
        ("static_vmp", "Static-param. VMP", C_STATIC),
        ("structured_raw", r"Structured (raw $V_c$)", C_RAW),
        ("joint_ekf", "Joint EKF (11D)", C_EKF),
        ("mean_field", "Endpoint mean field", C_MF),
    ]
    ys = np.arange(len(ordered_methods))[::-1]
    for y_pos, (m_key, lbl, col) in zip(ys, ordered_methods):
        row = lookup_sum[(m_key, "ALL")]
        rate = float(row["success_rate_pct"])
        spills = int(row["safety_violations"])
        # Subtle 100% background track
        ax_a.barh(y_pos, 100.0, height=0.50, color="#F1F5F9", edgecolor="none", zorder=1)
        ax_a.barh(y_pos, rate, height=0.50, color=col, edgecolor="none", alpha=0.94, zorder=3)
        txt = f"{rate:.0f}%"
        if spills > 0:
            ax_a.text(
                min(rate + 2.5, 98.0),
                y_pos,
                f"{rate:.0f}% ({spills} spills)",
                va="center",
                ha="left",
                fontsize=7.0,
                color=col,
            )
        else:
            ax_a.text(
                rate + 2.2,
                y_pos,
                txt,
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold" if m_key == "structured_unc" else "normal",
                color="#0F172A" if m_key == "structured_unc" else C_SPINE,
            )

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([lbl for _, lbl, _ in ordered_methods], fontsize=7.6)
    ax_a.set_xlim(0.0, 154.0)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_a.set_xlabel("Precision landing & safety rate")
    ax_a.set_title("Closed-loop success (80 trials)")

    # -------- Panels b & c: Multi-Step Rollout RMSE & 95% Interval Coverage --------
    horizons = [1, 5, 10, 25]
    xh = np.arange(len(horizons), dtype=np.float64)
    fc_specs = [
        ("structured", "Structured + LR (Ours)", C_OURS, "o", "-"),
        ("joint_ekf", "Joint EKF (11D)", C_EKF, "s", "--"),
        ("static_vmp", "Static-param. VMP", C_STATIC, "^", "-."),
        ("structured_raw", r"Structured (raw $V_c$)", C_RAW, "D", "-"),
        ("mean_field", "Endpoint mean field", C_MF, "v", ":"),
    ]

    style_axis(ax_b)
    panel_tag(ax_b, "b", x=-0.26)
    style_axis(ax_c)
    panel_tag(ax_c, "c", x=-0.24)

    ax_c.axhline(95.0, color=C_NOM, linestyle="--", linewidth=0.95, zorder=2)
    ax_c.text(3.03, 96.2, "Nominal 95%", ha="right", va="bottom", fontsize=6.9, color=C_NOM)

    handles, labels = [], []
    for m_key, lbl, col, mk, ls in fc_specs:
        rm_m, rm_lo, rm_hi = [], [], []
        cv_m, cv_lo, cv_hi = [], [], []
        for i, h in enumerate(horizons):
            by_seed_rm: dict[int, list[float]] = {}
            by_seed_cv: dict[int, list[float]] = {}
            for r in forecasts:
                if r["method"] == m_key and int(r["horizon"]) == h:
                    sd = int(r["seed"])
                    by_seed_rm.setdefault(sd, []).append(float(r["config_rmse"]))
                    by_seed_cv.setdefault(sd, []).append(float(r["coverage_95"]) * 100.0)
            m1, l1, h1 = mean_ci([float(np.mean(v)) for v in by_seed_rm.values()], seed=400 + i)
            m2, l2, h2 = mean_ci([float(np.mean(v)) for v in by_seed_cv.values()], seed=500 + i)
            rm_m.append(m1); rm_lo.append(l1); rm_hi.append(h1)
            cv_m.append(m2); cv_lo.append(l2); cv_hi.append(h2)

        z = 5 if m_key == "structured" else 3
        lw = 1.75 if m_key == "structured" else 1.35
        ax_b.fill_between(xh, rm_lo, rm_hi, color=col, alpha=0.11, linewidth=0, zorder=2)
        (ln,) = ax_b.plot(xh, rm_m, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=3.9, label=lbl, zorder=z)
        ax_c.fill_between(xh, cv_lo, cv_hi, color=col, alpha=0.11, linewidth=0, zorder=2)
        ax_c.plot(xh, cv_m, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=3.9, zorder=z)
        handles.append(ln)
        labels.append(lbl)

    ax_b.annotate(
        r"2.2–5.9$\times$ lower RMSE",
        xy=(1.85, 0.020),
        xytext=(0.12, 0.047),
        fontsize=6.8,
        color=C_OURS,
        arrowprops={"arrowstyle": "->", "color": C_OURS, "lw": 0.7, "shrinkA": 2, "shrinkB": 3},
    )
    ax_b.set_title("Multi-step rollout RMSE")
    ax_b.set_xticks(xh)
    ax_b.set_xticklabels([str(h) for h in horizons])
    ax_b.set_xlabel(r"Horizon $H$ (steps, $\Delta t = 0.04\,\mathrm{s}$)")
    ax_b.set_ylabel("Configuration RMSE (m, rad)")
    ax_b.set_ylim(0.0, 0.076)

    ax_c.set_title("Rollout 95% interval coverage")
    ax_c.set_xticks(xh)
    ax_c.set_xticklabels([str(h) for h in horizons])
    ax_c.set_xlabel(r"Horizon $H$ (steps)")
    ax_c.set_ylabel("Empirical 95% coverage (%)")
    ax_c.set_ylim(0.0, 104.0)
    ax_c.set_yticks([0, 25, 50, 75, 95])

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.63, -0.13),
        ncol=5,
        fontsize=7.3,
        handlelength=1.6,
        columnspacing=1.1,
    )
    save_both(fig, "gantry_results", also_svg=True)

    # -------- LaTeX Table 1: paper/tables/gantry_results.tex --------
    method_labels = [
        ("structured_unc", r"\textbf{Structured VMP + LR + Epistemic MPC (Ours)}"),
        ("structured_ce", r"Structured VMP + LR + Certainty-Equiv.\ MPC"),
        ("structured_raw", r"Structured VMP (uncalibrated raw $V_c$)"),
        ("static_vmp", r"Static-Parameter Structured VMP"),
        ("mean_field", r"Endpoint Mean-Field VMP"),
        ("joint_ekf", r"Joint State--Parameter EKF (11D)"),
        ("oracle", r"\textit{Oracle True Parameters (noisy sensors)}"),
    ]
    reg_cols = ["heavy_precision", "fast_high_gain", "midflight_release", "severe_noise_shift"]
    lines = [
        r"\begin{tabular}{lcccc|ccc}",
        r"\toprule",
        r" & \multicolumn{4}{c|}{\textbf{Successes / 20 (Mean Terminal Error, cm)}} & \multicolumn{3}{c}{\textbf{Aggregate (80 Trials)}} \\",
        r"\textbf{Method} & \textbf{Heavy} & \textbf{High-Gain} & \textbf{Payload Drop} & \textbf{2$\times$ Noise Shift} & \textbf{Success} & \textbf{Error (cm)} & \textbf{Spill Viol.} \\",
        r"\midrule",
    ]
    for m_key, tex_name in method_labels:
        if m_key == "oracle":
            lines.append(r"\midrule")
        cells = []
        for rg in reg_cols:
            r = lookup_sum[(m_key, rg)]
            cells.append(f"{r['successes']}/20 ({float(r['mean_tail_error_cm']):.1f})")
        ra = lookup_sum[(m_key, "ALL")]
        agg_succ = f"{ra['successes']}/80 ({float(ra['success_rate_pct']):.1f}\\%)"
        agg_err = f"{float(ra['mean_tail_error_cm']):.2f}"
        agg_viol = f"{ra['safety_violations']}"
        lines.append(f"{tex_name} & " + " & ".join(cells) + f" & {agg_succ} & {agg_err} & {agg_viol} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "gantry_results.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    configure_matplotlib()
    make_architecture_figure()
    make_foundations_figure()
    if (GANTRY_DIR / "episodes.csv").exists():
        make_gantry_hero_figure()
        make_gantry_figures_and_table()
        print("Built Computer Modern vector figures (Figures 1-4) and gantry_results.tex.")
    else:
        print("Built Figures 1-2 (gantry results pending).")


if __name__ == "__main__":
    main()
