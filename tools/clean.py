#!/usr/bin/env python3
"""Remove generated build artifacts and caches without touching archived results."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOTS = ("ctransition", "experiments", "tests", "tools")
GENERATED = ("build/site", "build/raytrace_gantry", "build/variational_dynamics_arxiv.tar.gz", "build/ARXIV_METADATA.txt")
TEX_SUFFIXES = (
    ".aux",
    ".bbl",
    ".blg",
    ".log",
    ".out",
    ".toc",
    ".xdv",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
)


def candidates(root: Path = ROOT) -> list[Path]:
    root = root.resolve()
    paths = {root / name for name in GENERATED}
    paths.add(root / ".DS_Store")
    for directory in CODE_ROOTS:
        source = root / directory
        if not source.exists():
            continue
        paths.update(source.rglob("__pycache__"))
        paths.update(source.rglob(".DS_Store"))
        paths.update(p for p in source.rglob("*.pyc") if "__pycache__" not in p.parts)
    for directory in ("paper", "supplement"):
        sub = root / directory
        if not sub.exists():
            continue
        paths.update(p for p in sub.glob("*") if p.name.endswith(TEX_SUFFIXES))
    result = []
    for path in sorted(paths):
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root) or path.resolve() == root:
            raise ValueError(f"Refusing cleanup through unsafe path: {path}")
        result.append(path)
    return result


def clean(root: Path = ROOT, *, dry_run: bool = False) -> list[Path]:
    paths = candidates(root)
    for path in paths:
        if not dry_run:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for path in clean(dry_run=args.dry_run):
        prefix = "would remove " if args.dry_run else "removed "
        print(prefix + str(path.relative_to(ROOT)))


if __name__ == "__main__":
    main()
