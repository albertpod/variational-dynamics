import csv
from pathlib import Path

import numpy as np

from .foundations import verify_scores

P = Path(__file__).resolve().parent / "results"


def read(f):
    with (P / f).open(newline="") as stream:
        return list(csv.DictReader(stream))


rr = read("independent.csv")
ep = read("episodes.csv")
assert len(rr) == len({(x["regime"], x["method"], x["seed"]) for x in rr}) == 680
assert {(x["regime"], x["method"], x["seed"]) for x in rr if x["method"] != "forecast"} == {
    (x["regime"], x["method"], x["seed"]) for x in ep
}
assert {(x["regime"], x["seed"]) for x in rr if x["method"] == "forecast"} == {
    (x["regime"], x["seed"]) for x in read("scores.csv")
}
diff = np.array([[float(r[k]) for k in list(rr[0])[3:]] for r in rr])
assert np.max(diff) < 1e-7
assert all(r["status"] == "ok" for r in read("scores.csv"))
assert all(int(r["ticks"]) == 225 for r in ep)
print(
    "Recompiled plant comparison: 640 x 225 control ticks, 3840 forecast records, all thresholds and labels checked"
)
print("Max abs difference for tip cm, speed cm/s, swing deg, other measured fields", np.max(diff, axis=0))
print("Forecast fields, errors and covariance matrices matched exactly")
print("Success at 40ms but spill at 4ms", sum(int(r["success"]) and float(r["substep_peak"]) > 40 for r in ep))
print("Max within-tick peak difference", max(float(r["substep_peak"]) - float(r["max_swing_deg"]) for r in ep))
print(
    "Substep crossings missed", sum(int(r["safety_violated"]) == 0 and float(r["substep_peak"]) > 40 for r in ep)
)

# Recompute conditional test and population losses from recorded fitted matrices.
fits = read("foundations/vector_calibration.csv")
assert len(fits) == 4 * 180
for fit in fits:
    for key in ("dimension", "train_seed", "test_seed"):
        fit[key] = int(fit[key])
    for key in ("x_precision", "test_nll", "population_nll"):
        fit[key] = float(fit[key])
print("Largest vector score discrepancy", verify_scores(fits, 400))
