"""Read a complete local rerun or the compressed reference, never a mixture."""

import json
from pathlib import Path
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent / "results" / "jobs"


def records(forecasts_only=False):
    def wanted(name):
        return not forecasts_only or "-forecast-" in name

    if OUT.exists():
        paths = sorted(OUT.glob("*.json"))
        if len(paths) != 680:
            raise ValueError("Incomplete rerun. Finish all 680 jobs before analysis.")
        for path in paths:
            if wanted(path.name):
                yield json.loads(path.read_text())
    else:
        with ZipFile(OUT.with_suffix(".zip")) as archive:
            for name in sorted(archive.namelist()):
                if wanted(name):
                    yield json.loads(archive.read(name))
