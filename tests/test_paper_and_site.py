#!/usr/bin/env python3
"""Verify bibliography closure, manuscript cleanliness, typing standards, Lean 4 hygiene, and static website."""

from __future__ import annotations

import ast
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.build_arxiv import build_arxiv_package
from tools.clean import clean


class SiteParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()
        self.images: list[tuple[str, str | None]] = []
        self.videos: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if "id" in values and values["id"] is not None:
            self.ids.add(values["id"])
        for key in ("href", "src", "poster"):
            val = values.get(key)
            if val is not None:
                self.links.append(val)
        if tag == "img":
            self.images.append((values.get("src") or "", values.get("alt")))
        if tag == "source":
            vsrc = values.get("src")
            if vsrc is not None:
                self.videos.append(vsrc)


def test_bibliography_and_hygiene() -> None:
    bib = (ROOT / "paper/references.bib").read_text()
    entries = {m.group(1).strip() for m in re.finditer(r"@[A-Za-z]+\{([^,]+),", bib)}
    assert entries, "No entries parsed in paper/references.bib"
    cited: set[str] = set()

    forbidden_terms = (
        "RxInfer",
        "ForneyLab",
        "ReactiveMP",
        "ContinuousTransitionMessagePassingRules",
        "Eindhoven",
        "BIASlab",
        "Anonymous Authors",
        "Stanford Helicopter",
        "dm_control",
        "L4DC",
    )
    for doc_path in (
        ROOT / "paper/main.tex",
        ROOT / "supplement/derivations.tex",
        ROOT / "LICENSE",
        ROOT / "README.md",
        ROOT / ".github/workflows/pages.yml",
    ):
        src = doc_path.read_text()
        for term in forbidden_terms:
            assert term not in src, f"Forbidden or legacy term '{term}' found in {doc_path.name}"

    for tex_path in (ROOT / "paper/main.tex", ROOT / "supplement/derivations.tex"):
        src = tex_path.read_text()
        assert "Albert Podusenko" in src and "Thijs van de Laar" in src
        for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]+)\}", src):
            cited.update(k.strip() for k in m.group(1).split(",") if not k.strip().startswith("#"))

    for term in ("RxInfer", "ForneyLab", "ReactiveMP", "ContinuousTransitionMessagePassingRules"):
        assert term not in bib, f"Forbidden entry '{term}' remains in references.bib"

    missing = sorted(cited - entries)
    assert not missing, f"Missing BibTeX keys: {missing}"

    # Verify Lean 4 formalization exists and contains zero active `sorry` tactics
    lean_file = ROOT / "lean/CTransition.lean"
    assert lean_file.exists(), "Missing lean/CTransition.lean"
    code_lines = []
    in_block_comment = False
    for raw_line in lean_file.read_text().splitlines():
        if "/-" in raw_line:
            in_block_comment = True
        if not in_block_comment:
            code_lines.append(raw_line.split("--", 1)[0])
        if "-/" in raw_line:
            in_block_comment = False
    active_code = "\n".join(code_lines)
    assert not re.search(r"\bsorry\b", active_code), "Found active `sorry` in lean/CTransition.lean"


def test_packaging_typing_and_cleanliness() -> None:
    for legacy in (
        ".internal",
        "experiments/core",
        "experiments/pushing",
        "experiments/mujoco",
        "research",
        "paper/checklist.tex",
        "paper/neurips_2026.sty",
    ):
        assert not (ROOT / legacy).exists(), f"Legacy submission artifact still present: {legacy}"

    assert (ROOT / "pyproject.toml").exists(), "Missing PEP 621 pyproject.toml"
    assert (ROOT / "requirements-lock.txt").exists(), "Missing pinned requirements-lock.txt"
    assert (ROOT / "ctransition/py.typed").exists(), "Missing PEP 561 py.typed marker"

    # Enforce 100% parameter and return type annotations across all Python modules
    for folder in ("ctransition", "experiments", "tools", "tests"):
        for py_path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(py_path.read_text(), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    untyped = [
                        a.arg
                        for a in node.args.args + node.args.kwonlyargs
                        if a.arg not in ("self", "cls") and a.annotation is None
                    ]
                    assert not untyped, f"Missing parameter type annotations in {py_path.name}:{node.lineno} ({untyped})"
                    assert node.returns is not None, f"Missing return annotation in {py_path.name}:{node.lineno} ({node.name})"
            if py_path.name != "__init__.py":
                imported: set[str] = set()
                for stmt in tree.body:
                    if isinstance(stmt, ast.Import):
                        for alias in stmt.names:
                            imported.add(alias.asname or alias.name.split(".")[0])
                    elif isinstance(stmt, ast.ImportFrom) and stmt.module != "__future__":
                        for alias in stmt.names:
                            if alias.name != "*":
                                imported.add(alias.asname or alias.name)
                used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                unused = sorted(imported - used)
                assert not unused, f"Unused imports in {py_path.relative_to(ROOT)}: {unused}"

    referenced: set[str] = set()
    tex_path = ROOT / "paper/main.tex"
    text = tex_path.read_text()
    for raw in re.findall(r"\\(?:includegraphics(?:\[[^]]*\])?|input)\{([^}]+)\}", text):
        target = (tex_path.parent / raw).resolve()
        assert target.exists(), f"Missing manuscript asset referenced in main.tex: {raw}"
        if target.parent == ROOT / "paper/figures":
            referenced.add(target.stem)

    for fig in (ROOT / "paper/figures").iterdir():
        if fig.suffix in (".pdf", ".svg", ".png", ".tex"):
            assert fig.stem in referenced, f"Unreferenced figure left in paper/figures/: {fig.name}"

    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        (r / "results").mkdir()
        (r / "results/data.csv").write_text("ok")
        (r / "build/site").mkdir(parents=True)
        (r / "build/site/index.html").write_text("gen")
        (r / "paper").mkdir()
        (r / "paper/main.pdf").write_text("pdf")
        (r / "paper/main.aux").write_text("aux")
        clean(r)
        assert (r / "results/data.csv").exists()
        assert (r / "paper/main.pdf").exists()
        assert not (r / "build/site").exists()
        assert not (r / "paper/main.aux").exists()


def test_site() -> None:
    subprocess.run([sys.executable, str(ROOT / "tools/build_site.py")], check=True)
    site_dir = ROOT / "build/site"
    html_text = (site_dir / "index.html").read_text()
    assert "<!--" not in html_text, "Unexpanded template placeholder remains in build/site/index.html"
    assert "Albert Podusenko" in html_text and "Thijs van de Laar" in html_text
    for forbidden in ("RxInfer", "ForneyLab", "Eindhoven", "BIASlab", "Senoz", "Şenöz"):
        assert forbidden not in html_text, f"Forbidden text '{forbidden}' found on website"

    parser = SiteParser()
    parser.feed(html_text)
    required_ids = {"top", "highlights", "regimes", "abstract", "method", "videos", "results", "code", "bibtex"}
    assert required_ids <= parser.ids, f"Missing site section IDs: {required_ids - parser.ids}"
    assert len(parser.videos) >= 11, f"Expected at least 11 embedded 3D MP4 videos, found {len(parser.videos)}"
    assert parser.images and all(alt and alt.strip() for _, alt in parser.images), "Every <img> must have alt text"

    for link in parser.links:
        if link in {"https://github.com/albertpod/variational-dynamics", "https://arxiv.org/abs/2612.43065"}:
            continue
        sp = urlsplit(link)
        assert not sp.scheme and not sp.netloc, f"External dependency in self-contained site: {link}"
        if not sp.path:
            continue
        target = (site_dir / unquote(sp.path)).resolve()
        assert target.exists(), f"Broken local site asset link: {link}"

    for pdf_name in ("paper.pdf", "supplement.pdf"):
        data = (site_dir / pdf_name).read_bytes()
        assert data.startswith(b"%PDF") and len(data) > 10_000, f"Invalid PDF on site: {pdf_name}"


def test_arxiv_bundle() -> None:
    archive = build_arxiv_package()
    assert archive.exists() and archive.stat().st_size > 50_000
    with tarfile.open(archive, mode="r:gz") as tar:
        names = set(tar.getnames())
        assert "00README.json" not in names, "Let arXiv Submission v1.5 generate 00README.json natively"
        assert "main.tex" in names
        assert "main_refs.tex" in names
        assert "anc/derivations.pdf" in names
        assert "anc/CTransition.lean" in names
        assert "main.pdf" not in names, "arXiv rejects archives containing compiled main.pdf"
        assert "references.bib" not in names, "Unused .bib file should not be shipped alongside prebuilt main_refs.tex"
        assert not any(n.endswith(".svg") or "/._" in n or n.endswith(".DS_Store") for n in names)
        main_tex_member = tar.extractfile("main.tex")
        assert main_tex_member is not None
        tex_text = main_tex_member.read().decode("ascii")
        assert tex_text.startswith("\\pdfoutput=1\n"), "arXiv main.tex must start with \\pdfoutput=1"
        for raw in re.findall(r"\\(?:includegraphics(?:\[[^]]*\])?|input)\{([^}]+)\}", tex_text):
            assert raw in names, f"Missing TeX dependency inside arXiv tarball: {raw}"


class PaperAndSiteTests(unittest.TestCase):
    def test_bibliography_and_hygiene(self) -> None:
        test_bibliography_and_hygiene()

    def test_packaging_typing_and_cleanliness(self) -> None:
        test_packaging_typing_and_cleanliness()

    def test_site(self) -> None:
        test_site()

    def test_arxiv_bundle(self) -> None:
        test_arxiv_bundle()


def main() -> None:
    test_bibliography_and_hygiene()
    test_packaging_typing_and_cleanliness()
    test_site()
    test_arxiv_bundle()
    print("Paper, arXiv bundle, Lean 4 hygiene, packaging/typing standards, bibliography, figures, and website verified.")


if __name__ == "__main__":
    main()
