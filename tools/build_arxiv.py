#!/usr/bin/env python3
"""Build a clean, AutoTeX-ready arXiv submission bundle and copy-paste metadata sheet.

Outputs:
  - build/variational_dynamics_arxiv.tar.gz:
      POSIX tar.gz archive stripped of macOS extended attributes, compiled main.pdf,
      and unused .bib/.svg files, containing:
        * 00README.json (declaring main.tex as top-level pdflatex source)
        * main.tex (with \\pdfoutput=1 prepended on line 1 for arXiv AutoTeX)
        * main_refs.tex
        * tables/gantry_results.tex
        * figures/{factor_graph_architecture,foundations_calibration,gantry_strip,gantry_results}.pdf
        * anc/{derivations.pdf,CTransition.lean} (arXiv ancillary files)
  - build/ARXIV_METADATA.txt:
      Copy-pasteable Title, Authors, macro-free MathJax Abstract, Categories, and Comments
      for https://arxiv.org/submit.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
BUILD_DIR = ROOT / "build"
ARCHIVE_PATH = BUILD_DIR / "variational_dynamics_arxiv.tar.gz"
METADATA_PATH = BUILD_DIR / "ARXIV_METADATA.txt"

FIGURE_FILES: tuple[str, ...] = (
    "figures/factor_graph_architecture.pdf",
    "figures/foundations_calibration.pdf",
    "figures/gantry_strip.pdf",
    "figures/gantry_results.pdf",
)

ARXIV_ABSTRACT = (
    "Online adaptive control from noisy observations confronts two coupled variational errors: "
    "factorizing consecutive states induces errors-in-variables attenuation in learned dynamics, "
    "while separating states from parameters yields overconfident \"complete-data\" parameter posteriors. "
    "We formulate a self-contained message-passing calculus for the four-port continuous transition factor "
    "$f(y,x,\\theta,W)=\\mathcal{N}(y\\mid K(\\theta)x,W^{-1})$ under the structured family "
    "$q(y,x)q(\\theta)q(W)$, closing Gaussian and Wishart updates across all ports without inverting "
    "$K(\\theta)$ or padding companion $\\mathrm{VAR}(p)$ lags with artificial noise. We prove an exact "
    "endpoint-factorization gap theorem, show that linear-response differentiation at the variational fixed "
    "point recovers the exact Schur-complement marginal parameter covariance on block-Gaussian systems "
    "($94$--$98\\%$ vs. $40$--$61\\%$ raw empirical $95\\%$ coverage), and propagate parameter covariance "
    "into value-convolved backward control messages for positive-semidefinite epistemic caution that remains "
    "finite in the deterministic-plant limit. All core algebraic propositions are machine-checked in Lean 4. "
    "On a 3D MuJoCo 4.2 underactuated slung-payload gantry with unknown parameters, unannounced mid-flight "
    "mass release, and doubled sensor noise, recursive two-level message passing achieves $100.0\\%$ ($80/80$) "
    "precision landing ($0.40\\,\\mathrm{cm}$ mean error, zero anti-spill violations) in $15.5\\,\\mathrm{ms}$ "
    "per $40\\,\\mathrm{ms}$ physical tick---outperforming endpoint mean field ($27.5\\%$), uncalibrated VMP "
    "($91.2\\%$), static-parameter VMP ($93.8\\%$), and monolithic $11\\mathrm{D}$ joint EKF ($85.0\\%$). "
    "Project page, code, and Lean 4 proofs: https://albertpod.github.io/variational-dynamics/"
)


def _add_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 1766707200  # deterministic POSIX timestamp
    tar.addfile(info, io.BytesIO(payload))


def build_arxiv_package() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="ascii")
    if not main_tex.startswith("\\pdfoutput=1"):
        arxiv_main_tex = "\\pdfoutput=1\n" + main_tex
    else:
        arxiv_main_tex = main_tex

    readme_spec = {
        "sources": [
            {"filename": "main.tex", "usage": "toplevel"},
            {"filename": "anc/derivations.pdf", "usage": "ancillary"},
            {"filename": "anc/CTransition.lean", "usage": "ancillary"},
        ],
        "process": {"compiler": "pdflatex"},
    }

    required_files: list[tuple[str, Path]] = [
        ("main_refs.tex", PAPER_DIR / "main_refs.tex"),
        ("tables/gantry_results.tex", PAPER_DIR / "tables/gantry_results.tex"),
        *[(rel, PAPER_DIR / rel) for rel in FIGURE_FILES],
        ("anc/derivations.pdf", ROOT / "supplement/derivations.pdf"),
        ("anc/CTransition.lean", ROOT / "lean/CTransition.lean"),
    ]
    for _, src in required_files:
        if not src.exists():
            raise FileNotFoundError(f"Missing required arXiv source file: {src.relative_to(ROOT)}")

    with tarfile.open(ARCHIVE_PATH, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        _add_bytes(tar, "00README.json", (json.dumps(readme_spec, indent=2) + "\n").encode("utf-8"))
        _add_bytes(tar, "main.tex", arxiv_main_tex.encode("ascii"))
        for arcname, src in required_files:
            _add_bytes(tar, arcname, src.read_bytes())

    metadata_text = "\n".join(
        [
            "=== arXiv Submission Metadata (https://arxiv.org/submit) ===",
            "",
            "1. Upload File:",
            f"   {ARCHIVE_PATH}",
            "",
            "2. License (recommended):",
            "   CC BY 4.0 (Creative Commons Attribution 4.0 International) or arXiv.org perpetual non-exclusive license",
            "",
            "3. Primary Category & Cross-Lists:",
            "   Primary:    cs.LG  (Machine Learning)  [or eess.SY (Systems and Control)]",
            "   Cross-list: eess.SY (Systems and Control), cs.RO (Robotics), stat.ML (Machine Learning)",
            "",
            "4. Title:",
            "   Structured Variational Message Passing for Online Identification and Uncertainty-Aware Control",
            "",
            "5. Authors:",
            "   Albert Podusenko, Thijs van de Laar",
            "",
            "6. Abstract (macro-free arXiv MathJax format — paste directly):",
            ARXIV_ABSTRACT,
            "",
            "7. Comments:",
            "   11 pages, 4 figures, 1 table. Ancillary files include companion step-by-step mathematical derivations (anc/derivations.pdf) and machine-checked Lean 4 proofs (anc/CTransition.lean, 27 theorems, 0 sorry). Project page and code: https://albertpod.github.io/variational-dynamics/",
            "",
        ]
    )
    METADATA_PATH.write_text(metadata_text, encoding="utf-8")
    print(f"Built arXiv bundle: {ARCHIVE_PATH.relative_to(ROOT)} ({ARCHIVE_PATH.stat().st_size // 1024} KiB)")
    print(f"Wrote metadata sheet: {METADATA_PATH.relative_to(ROOT)}")
    return ARCHIVE_PATH


def main() -> None:
    build_arxiv_package()


if __name__ == "__main__":
    main()
