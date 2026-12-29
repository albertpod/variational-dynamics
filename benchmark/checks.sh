#!/bin/sh
set -eu
unset PYTHONOPTIMIZE
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p benchmark/results/checks
"$PYTHON" -B -m unittest benchmark.test_numerics tests.test_ctransition_core
for test in test_solver regressions verify_response verify_forecast analyze interaction chart validate; do
    "$PYTHON" -B -m "benchmark.$test" > "benchmark/results/checks/$test.txt" 2>&1 || { cat "benchmark/results/checks/$test.txt"; exit 1; }
    echo "passed $test"
done
