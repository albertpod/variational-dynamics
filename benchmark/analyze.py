"""Check row-level invariants, then generate paired cluster summaries."""

import collections
import csv
import math

import numpy as np

from .run import BENCHMARK_REGIMES, METHODS, OUT, forecast


def save(name, rows):
    with open(OUT.parent / (name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def avg(rows, k):
    return float(np.mean([x[k] for x in rows]))


def ci(x):
    y = np.array(x, float)
    ix = np.random.default_rng(3001).integers(0, len(y), (20000, len(y)))
    return dict(
        estimate=y.mean(), lower=np.percentile(y[ix].mean(1), 2.5), upper=np.percentile(y[ix].mean(1), 97.5)
    )


def score(r):
    error = np.array(r["error"])
    C = np.array(r["covariance"])
    assert np.allclose(C, C.T) and np.linalg.eigvalsh(C).min() > 0
    alt = (4 * np.log(2 * np.pi) + np.linalg.slogdet(C)[1] + error @ np.linalg.solve(C, error)) / 8
    assert abs(alt - r["nll"]) < 1e-8 * max(1, abs(alt))
    assert r["coverage"] == np.mean(abs(error) <= 1.96 * np.sqrt(C.diagonal()))
    assert np.isclose(error[:2] @ error[:2] / 2, r["position_mse"])
    assert np.isclose(error[2:] @ error[2:] / 2, r["angle_mse"])
    return abs(alt - r["nll"])


def main():
    controls = []
    predictions = []
    diagnostics = collections.defaultdict(list)
    timings = collections.defaultdict(list)
    from .records import records

    for j in records():
        if "trace" in j:
            r = j["rows"][0]
            controls.append(r)
            assert len(j["trace"]) == r["ticks"]
            if not r["failure"]:
                ar = np.array(j["trace"])
                assert len(ar) == 225
                np.testing.assert_allclose(ar[-15:, :2].mean(0), [r["tail_error_cm"], r["tail_speed_cms"]])
                assert (
                    int(ar[-15:, 0].mean() < 2 and ar[-15:, 1].mean() < 4 and max(ar[:, 2]) <= 40) == r["success"]
                )
                timings[r["method"]].extend(ar[:, 4:6])
                assert r["safety_violated"] == (max(ar[:, 2]) > 40)
            diagnostics["control", r["method"]].extend(j["diagnostics"])
        else:
            predictions.extend(j["rows"])
            for x in j["diagnostics"]:
                diagnostics["forecast", x["method"]].append(x)
    assert len(controls) == 640 and {(r["regime"], r["method"], r["seed"]) for r in controls} == {
        (g, m, s) for g in BENCHMARK_REGIMES for m in METHODS for s in range(2000, 2020)
    }
    assert len(predictions) == 3840 and {
        (r["regime"], r["method"], r["seed"], r["origin"], r["horizon"]) for r in predictions
    } == {
        (g, m, s, o, h)
        for g in BENCHMARK_REGIMES
        for m in forecast.METHODS
        for s in range(3000, 3010)
        for o in forecast.ORIGINS
        for h in forecast.HORIZONS
    }
    print(
        "control failures",
        sum(x["failure"] is not None for x in controls),
        "forecast failures",
        sum(x["status"] != "ok" for x in predictions),
    )
    print("max independent NLL discrepancy", max(score(x) for x in predictions if x["status"] == "ok"))
    save("episodes", controls)
    save("scores", [{k: v for k, v in x.items() if k not in ("error", "covariance")} for x in predictions])
    audits = []
    for (domain, m), rr in diagnostics.items():
        if not rr:
            continue
        counts = collections.Counter(x["status"] for x in rr)
        rc = [x for x in rr if x.get("restarts", 0)]
        assert all(x["residual"] < 1e-9 for x in rr)
        assert all(x["rho"] < 1 and x["skew"] <= 1e-4 and not x["active"] for x in rr if x["status"] == "accepted")
        audits.append(
            dict(
                domain=domain,
                method=m,
                n=len(rr),
                restarted=len(rc),
                active=sum(x["active"] for x in rr),
                residual_max=max(x["residual"] for x in rr),
                rho_max=max([x.get("rho", 0.0) for x in rr]),
                skew_max=max(x.get("skew", 0.0) for x in rr),
                **counts,
            )
        )
    save("diagnostics", audits)
    costs = []
    for m, xx in timings.items():
        p, q = np.array(xx).T
        costs.append(
            dict(
                method=m,
                n=len(p),
                planning_mean_ms=p.mean(),
                estimation_mean_ms=q.mean(),
                both_median_ms=np.median(p + q),
                both_p95_ms=np.percentile(p + q, 95),
                over40_fraction=np.mean(p + q > 40),
            )
        )
    save("timing", costs)
    summary = []
    pairs = []
    fs = []
    fp = []
    contrasts = [
        ("structured_unc", "joint_ekf"),
        ("structured_unc", "structured_ce"),
        ("structured_unc", "static_vmp"),
        ("structured_unc", "structured_raw"),
        ("structured_unc", "mean_field"),
        ("structured_unc", "mean_field_lr"),
        ("structured_raw", "mean_field"),
        ("mean_field_lr", "mean_field"),
    ]
    for g in ["ALL", *BENCHMARK_REGIMES]:
        grouped = {m: [x for x in controls if g in ("ALL", x["regime"]) and x["method"] == m] for m in METHODS}
        for m, rr in grouped.items():
            ok = [x for x in rr if not x["failure"]]
            summary.append(
                dict(
                    regime=g,
                    method=m,
                    n=len(rr),
                    success=sum(x["success"] for x in rr),
                    incomplete=len(rr) - len(ok),
                    sustained=sum(x["sustained"] for x in ok),
                    spills=sum(x["safety_violated"] for x in ok),
                    substep_spills=sum(x["substep_peak"] > 40 for x in ok),
                    **{
                        k: avg(ok, k)
                        for k in [
                            "tail_error_cm",
                            "tail_speed_cms",
                            "max_swing_deg",
                            "final_log_param_error",
                            "end_cm",
                            "end_speed",
                        ]
                    },
                )
            )
        for a, b in contrasts:
            for k in ["success", "max_swing_deg", "tail_error_cm", "final_log_param_error"]:
                left = {(x["seed"], x["regime"]): x[k] for x in grouped[a] if k in x}
                right = {(x["seed"], x["regime"]): x[k] for x in grouped[b] if k in x}
                ids = sorted(left.keys() & right.keys())
                ds = [
                    np.mean([(left[x] - right[x]) * (100 if k == "success" else 1) for x in ids if x[0] == s])
                    for s in sorted({i[0] for i in ids})
                ]
                pairs.append(dict(regime=g, first=a, second=b, metric=k, n=len(ids), **ci(ds)))
        for h in forecast.HORIZONS:
            by = {}
            for m in forecast.METHODS:
                rr = [
                    x for x in predictions if g in ("ALL", x["regime"]) and x["method"] == m and x["horizon"] == h
                ]
                valid = [x for x in rr if x["status"] == "ok"]
                by[m] = {(x["seed"], x["regime"], x["origin"]): x for x in valid}
                fs.append(
                    dict(
                        regime=g,
                        method=m,
                        horizon=h,
                        n=len(valid),
                        failed=len(rr) - len(valid),
                        position_rmse_cm=100 * math.sqrt(avg(valid, "position_mse")),
                        angle_rmse_deg=math.degrees(math.sqrt(avg(valid, "angle_mse"))),
                        nll=avg(valid, "nll"),
                        coverage=avg(valid, "coverage"),
                    )
                )
            for a, b in contrasts:
                if a not in by or b not in by:
                    continue
                ids = sorted(by[a].keys() & by[b].keys())
                keys = sorted({i[0] for i in ids})
                ix = np.random.default_rng(3003).integers(0, len(keys), (20000, len(keys)))
                for k in ["nll", "coverage", "position_mse", "angle_mse"]:

                    def dep(m):
                        return np.array([np.mean([by[m][i][k] for i in ids if i[0] == s]) for s in keys])

                    def trans(x):
                        if k == "position_mse":
                            return 100 * np.sqrt(x)
                        if k == "angle_mse":
                            return np.degrees(np.sqrt(x))
                        return x

                    l, r = dep(a), dep(b)
                    z = trans(l[ix].mean(1)) - trans(r[ix].mean(1))
                    fp.append(
                        dict(
                            regime=g,
                            horizon=h,
                            first=a,
                            second=b,
                            metric={"position_mse": "position_rmse_cm", "angle_mse": "angle_rmse_deg"}.get(k, k),
                            n=len(ids),
                            estimate=trans(l.mean()) - trans(r.mean()),
                            lower=np.percentile(z, 2.5),
                            upper=np.percentile(z, 97.5),
                        )
                    )
    for name, data in [("summary", summary), ("paired", pairs), ("forecast-summary", fs), ("forecast-paired", fp)]:
        save(name, data)
    print("all per-row, convergence and key checks passed")


if __name__ == "__main__":
    main()
