import csv

import numpy as np

from .analyze import BENCHMARK_REGIMES, OUT, ci, save

rows = list(csv.DictReader(open(OUT.parent / "episodes.csv")))
out = []
for reg in ["ALL", *BENCHMARK_REGIMES]:
    for k in ("success", "sustained", "tail_error_cm", "final_log_param_error", "max_swing_deg"):

        def a(method):
            return np.array(
                [
                    np.mean(
                        [
                            float(r[k])
                            for r in rows
                            if r["method"] == method and int(r["seed"]) == s and reg in ("ALL", r["regime"])
                        ]
                    )
                    for s in range(2000, 2020)
                ]
            ) * (100 if k in ("success", "sustained") else 1)

        S, B, M, N = map(a, ["structured_unc", "structured_raw", "mean_field_lr", "mean_field"])
        for name, v in [
            ("structure_without_lr", B - N),
            ("structure_with_lr_policy", S - M),
            ("lr_structured", S - B),
            ("lr_mean_field", M - N),
            ("interaction", (S - B) - (M - N)),
        ]:
            out.append(dict(regime=reg, metric=k, effect=name, **ci(v)))
save("factorial", out)
