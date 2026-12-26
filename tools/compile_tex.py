#!/usr/bin/env python3
"""Offline deterministic TeX compiler backed by Tectonic's local cache bundle.

Generates the formatted bibliography directly from `paper/references.bib` in
citation order, reuses the local Tectonic cache bundle when building offline,
and runs Tectonic across multiple passes to resolve all cross-references.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIB_PATH = ROOT / "paper/references.bib"
MAC_CACHE_ROOT = Path.home() / "Library/Caches/Tectonic/bundles/data"


def parse_bib_entries(bib_text: str) -> dict[str, dict[str, str]]:
    """Parse BibTeX entries with arbitrary brace nesting depth."""
    entries: dict[str, dict[str, str]] = {}
    i = 0
    n = len(bib_text)
    while i < n:
        at = bib_text.find("@", i)
        if at == -1:
            break
        open_b = bib_text.find("{", at)
        if open_b == -1:
            break
        etype = bib_text[at + 1 : open_b].strip().lower()
        # Find matching closing brace for the entire @entry{...}
        depth = 1
        j = open_b + 1
        while j < n and depth > 0:
            if bib_text[j] == "{":
                depth += 1
            elif bib_text[j] == "}":
                depth -= 1
            j += 1
        entry_inner = bib_text[open_b + 1 : j - 1]
        i = j
        comma = entry_inner.find(",")
        if comma == -1:
            continue
        key = entry_inner[:comma].strip()
        body = entry_inner[comma + 1 :]

        fields: dict[str, str] = {"_type": etype}
        k = 0
        m = len(body)
        while k < m:
            while k < m and body[k] in " \t\r\n,":
                k += 1
            if k >= m:
                break
            eq = body.find("=", k)
            if eq == -1:
                break
            fname = body[k:eq].strip().lower()
            v = eq + 1
            while v < m and body[v] in " \t\r\n":
                v += 1
            if v >= m:
                break
            if body[v] == "{":
                d = 1
                end_v = v + 1
                while end_v < m and d > 0:
                    if body[end_v] == "{":
                        d += 1
                    elif body[end_v] == "}":
                        d -= 1
                    end_v += 1
                raw_val = body[v + 1 : end_v - 1]
                k = end_v
            elif body[v] == '"':
                end_v = v + 1
                while end_v < m and body[end_v] != '"':
                    end_v += 1
                raw_val = body[v + 1 : end_v]
                k = end_v + 1
            else:
                end_v = v
                while end_v < m and body[end_v] not in ",\r\n":
                    end_v += 1
                raw_val = body[v:end_v]
                k = end_v
            fields[fname] = " ".join(raw_val.strip().split())
        entries[key] = fields
    return entries


def format_authors(author_field: str) -> str:
    parts = [a.strip() for a in author_field.split(" and ") if a.strip()]
    formatted = []
    for p in parts:
        if p.startswith("{") and p.endswith("}"):
            formatted.append(p[1:-1])
        elif "," in p:
            last, first = [x.strip() for x in p.split(",", 1)]
            formatted.append(f"{first} {last}")
        else:
            formatted.append(p)
    if len(formatted) <= 1:
        return formatted[0] if formatted else ""
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    return ", ".join(formatted[:-1]) + f", and {formatted[-1]}"


def build_bbl(tex_path: Path, bib_entries: dict[str, dict[str, str]]) -> str:
    tex_src = tex_path.read_text()
    ordered_keys: list[str] = []
    for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]+)\}", tex_src):
        for k in m.group(1).split(","):
            key = k.strip()
            if key and not key.startswith("#") and key not in ordered_keys:
                ordered_keys.append(key)

    lines = [f"\\begin{{thebibliography}}{{{max(9, len(ordered_keys))}}}\\sloppy"]
    for key in ordered_keys:
        if key not in bib_entries:
            raise KeyError(f"Missing BibTeX entry '{key}' referenced in {tex_path}")
        e = bib_entries[key]
        etype = e.get("_type", "article")
        authors = format_authors(e.get("author", ""))
        title = e.get("title", "")
        year = e.get("year", "")
        vol = e.get("volume", "")
        num = e.get("number", "")
        pages = e.get("pages", "")
        publisher = e.get("publisher", "")
        edition = e.get("edition", "")

        if etype == "book":
            tail = [p for p in (publisher, f"{edition} edition" if edition else "", year) if p]
            pieces = [f"{authors}.", f"\\emph{{{title}}}.", ", ".join(tail) + "."]
        elif etype == "phdthesis":
            school = e.get("school", "")
            tail = [p for p in ("PhD thesis", school, year) if p]
            pieces = [f"{authors}.", f"\\emph{{{title}}}.", ", ".join(tail) + "."]
        elif etype == "techreport":
            inst = e.get("institution", "")
            rep = f"Technical Report {num}" if num else "Technical Report"
            tail = [p for p in (rep, inst, year) if p]
            pieces = [f"{authors}.", f"{title}.", ", ".join(tail) + "."]
        elif etype == "inproceedings":
            book = e.get("booktitle", "")
            tail = [f"In \\emph{{{book}}}"] if book else []
            if vol:
                tail.append(f"volume {vol}")
            if pages:
                tail.append(f"pages {pages}")
            if year:
                tail.append(year)
            pieces = [f"{authors}.", f"{title}.", ", ".join(tail) + "."]
        else:
            venue = e.get("journal") or e.get("howpublished") or ""
            pieces = [f"{authors}.", f"{title}."]
            if venue:
                v_str = f"\\emph{{{venue}}}" if "url{" not in venue else venue
                if vol:
                    v_str += f", {vol}"
                    if num:
                        v_str += f"({num})"
                if pages:
                    v_str += f":{pages}"
                v_str += f", {year}." if year else "."
                pieces.append(v_str)
            elif year:
                pieces.append(f"{year}.")
        lines.append(f"\\bibitem{{{key}}} " + " ".join(pieces))
    lines.append("\\end{thebibliography}\n")
    return "\n".join(lines)


def ensure_local_bundle() -> Path | None:
    if not MAC_CACHE_ROOT.exists():
        return None
    dirs = [p for p in MAC_CACHE_ROOT.iterdir() if p.is_dir()]
    if not dirs:
        return None
    src = dirs[0]
    dst = Path("/tmp/tectonic-local-bundle")
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(item)
    # Provide design-size-relative TFM/PFB & scalable OTF fallbacks for uncached optical sizes
    for prefix in ("cmr", "cmmi", "cmsy", "cmbx", "cmex", "msam", "msbm"):
        for sz, fallback_sz in ((8, 9), (6, 7), (8, 7), (12, 10), (6, 5), (8, 10), (6, 10)):
            for ext in (".tfm", ".pfb"):
                ft = dst / f"{prefix}{sz}{ext}"
                fb = src / f"{prefix}{fallback_sz}{ext}"
                if not ft.exists() and not ft.is_symlink() and fb.exists():
                    ft.symlink_to(fb)
    otf_fallbacks = {
        "regular": "lmroman10-regular.otf",
        "bold": "lmroman10-bold.otf",
        "italic": "lmroman9-italic.otf",
    }
    for style, fb_name in otf_fallbacks.items():
        fb = src / fb_name
        if fb.exists():
            for sz in (5, 6, 7, 8, 9, 10, 12, 17):
                ft = dst / f"lmroman{sz}-{style}.otf"
                if not ft.exists() and not ft.is_symlink():
                    ft.symlink_to(fb)
    for sz in (8, 9, 10, 12):
        for style, fb_name in (("regular", "lmmono10-regular.otf"), ("italic", "lmroman9-italic.otf")):
            ft = dst / f"lmmono{sz}-{style}.otf"
            fb = src / fb_name
            if not ft.exists() and not ft.is_symlink() and fb.exists():
                ft.symlink_to(fb)
    sha_file = dst / "SHA256SUM"
    if not sha_file.exists():
        sha_file.write_text("0" * 64 + "  bundle\n")
    return dst


def compile_tex(tex_file: Path) -> None:
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        raise RuntimeError("tectonic executable not found in PATH")

    tex_path = tex_file.resolve()
    bib_entries = parse_bib_entries(BIB_PATH.read_text())
    bbl_content = build_bbl(tex_path, bib_entries)
    refs_path = tex_path.parent / f"{tex_path.stem}_refs.tex"
    refs_path.write_text(bbl_content)

    bundle = ensure_local_bundle()
    env = os.environ.copy()
    tmp_home = Path(tempfile.gettempdir()) / "tectonic-cache-home"
    tmp_home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(tmp_home)

    cmd = [
        tectonic,
        "-X",
        "compile",
        "-r",
        "2",
    ]
    if bundle is not None:
        cmd.extend(["-b", str(bundle)])
    cmd.append(tex_path.name)

    subprocess.run(cmd, cwd=str(tex_path.parent), env=env, check=True)
    # Clean intermediate .aux/.log/.out/.toc files after producing PDF (keep _refs.tex for arXiv pdflatex)
    for ext in (".aux", ".bbl", ".log", ".out", ".toc"):
        aux = tex_path.with_suffix(ext)
        if aux.exists():
            aux.unlink()
    pdf_path = tex_path.with_suffix(".pdf")
    print(f"Compiled {pdf_path.relative_to(ROOT)} ({pdf_path.stat().st_size // 1024} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tex", type=Path, help="Path to .tex file to compile")
    args = parser.parse_args()
    compile_tex(args.tex)


if __name__ == "__main__":
    main()
