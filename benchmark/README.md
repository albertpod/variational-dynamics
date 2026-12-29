# Reproduce the revised benchmark

Read [the report](REPORT.md) and [protocol](PROTOCOL.md) first. This package is derived from [albertpod/variational-dynamics](https://github.com/albertpod/variational-dynamics/tree/2822fc85afa615310640decb9914ce4c8f76ebf9). It contains the numerical implementation and results needed for this study. Run from the repository root. Keep the original archive and work on a copy because reruns replace output files.

## Environment

Python 3.11.18 on macOS arm64 was used. The resolved environment includes the transitive packages. Some wheels are platform-specific. The direct pins are separately included in the root requirements-lock.txt.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r benchmark/environment.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
```

To check saved outputs and rebuild the analyses, run `sh benchmark/checks.sh`. To repeat the full experiment, including a second independent simulator replay, run the following in sequence.

```sh
python -B experiments/foundations.py
python -B -m benchmark.run
python -B -m benchmark.independent
sh benchmark/checks.sh
```

The two gantry drivers each use six processes. Use ordinary Python with assertions enabled. The run includes the final deterministic restart policy. The earlier failed jobs in results/first-pass-failures.json and the partial pilot are historical diagnostics. The first execution used a recovery script to replace incomplete jobs after adding the restart policy. A fresh run already includes the policy in solver.py. Historical timing data and recovery history will differ.

## Evidence

Paths below are relative to benchmark/. Analysis reads the reference ZIP unless a local results/jobs directory exists. A partial directory stops analysis to prevent mixing runs.

- [results/jobs.zip](results/jobs.zip) contains 640 episode files and 40 forecast files. A control trace stores tip error in cm, speed in cm/s, swing degrees, log-parameter error, planning ms, estimation ms, two command coordinates and substep peak degrees. Each forecast job includes the raw four-component errors, 4×4 covariance matrices and status. A diagnostic row records projected convergence and the LR decision. Missing restart counts in the original trace mean zero.
- results/summary.csv, paired.csv and factorial.csv hold control estimates. success is a count in the summary and percentage-point difference in the paired and factorial tables. Positive errors and swing differences favor the second method. The factorial interaction is the structure effect with the LR policy minus the structure effect without it.
- results/forecast-summary.csv gives pooled errors, uncapped loss and coordinate-level coverage. results/forecast-paired.csv resamples cluster-level squared errors before taking roots. results/joint-calibration.csv tests 4D ellipsoids. results/scores.csv preserves individual origin scores. See [forecast details](FORECAST.md).
- [Foundations](FOUNDATIONS.md) covers the distinct scalar and vector estimators. The numerical tests use the bundled revised package and six upstream core cases. [The independent replay](results/independent.csv) records maximum differences by trial. Forecast rows have zero error after exact field comparison.

## Optional development media

Run `python experiments/gantry/evaluate.py --media` with clang++ and ffmpeg installed to generate seed 1502 videos, telemetry and a synchronized strip under benchmark/results/media/. The historical site and manuscript figures use the original archive.
