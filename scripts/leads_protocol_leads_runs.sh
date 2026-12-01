#!/usr/bin/env bash
# LEADS reference runs of the head-to-head on LEADS's StreamSpot protocol (run from the LEADS repository, which is
# only read and run):
#   1. LEADS's own scripts/reproduce_stagewise.sh: 12 settings (ALL / GFC / YDC / YDG x tau = 25 / 50 / 75 %,
#      training graphs of the paper), seed 23, P = 50, detectors original / stage-wise (per-cluster thresholds) /
#      stage-wise (out-of-fold thresholds), and its `leads summarize --stream` tables -> RUNS/seed23
#   2. stage-wise detection (per-cluster thresholds) with seeds 24-27 on the same 12 settings -> RUNS/seeds/stagewise
# Stage models are fitted with one worker process per run (`stagewise.workers=1`; the models do not depend on it),
# JOBS runs at a time. Then:
#   python scripts/leads_protocol_leads_vectors.py --runs RUNS/seed23 --work <scratch> --jobs 3
#   python scripts/leads_protocol_leads_reference.py --runs RUNS
#
# Usage: JOBS=3 LEADS_ROOT=/home/kiouche/leads-master scripts/leads_protocol_leads_runs.sh RUNS
set -euo pipefail

RUNS=$(realpath -m "${1:?usage: $0 RUNS_DIR}")
JOBS=${JOBS:-3}
LEADS_ROOT=${LEADS_ROOT:-/home/kiouche/leads-master}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 JOBS
cd "$LEADS_ROOT"

scripts/reproduce_stagewise.sh "$RUNS/seed23" --set stagewise.workers=1

jobs_file=$(mktemp)
trap 'rm -f "$jobs_file"' EXIT
for seed in 24 25 26 27; do
  for subset in ALL GFC YDC YDG; do
    for tau in 0.25 0.50 0.75; do
      printf '%q ' leads run configs/streamspot_stagewise.yaml --subset "$subset" --tau "$tau" --seed "$seed" \
        --group-size 50 --quiet --set stagewise.workers=1 --runs-dir "$RUNS/seeds/stagewise" >> "$jobs_file"
      echo >> "$jobs_file"
    done
  done
done
xargs -P "$JOBS" -I{} bash -c '{}' < "$jobs_file"
