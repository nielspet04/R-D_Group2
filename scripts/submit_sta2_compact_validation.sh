#!/usr/bin/env bash
# CPU checks, live quote, then wait for the requested validation-only job.
set -Eeuo pipefail
if (( $# )); then
    printf 'Usage: bash scripts/submit_sta2_compact_validation.sh\n' >&2
    exit 2
fi
if [[ "$(id -un)" != vsc39710 ]]; then
    printf 'Run this in Niels\047s vsc39710 VSC terminal.\n' >&2
    exit 2
fi
cd "$VSC_DATA/R-D_Group2"
sta2_python="$VSC_DATA/miniconda3/envs/rd_sta2_b200/bin/python"
preparation=results/sta2/compact-validation-preparation
mkdir -p logs "$preparation"
"$sta2_python" scripts/verify_sta2_compact_validation.py prepare --report "$preparation/preflight.json"
if "$sta2_python" - "$preparation/preflight.json" <<'PY'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["reusable"] else 1)
PY
then
    printf 'Completed shared artifacts are already verified; no GPU job submitted.\n'
    exit 0
fi
queue=$(squeue -M mindwell -u "$USER" -n sta2-cmp-val-b200 -h -o '%i|%T')
active=$(printf '%s\n' "$queue" | awk -F'|' '$1 ~ /^[[:space:]]*[0-9]+$/ {print}')
if [[ -n "$active" ]]; then
    printf 'A compact validation job already exists; follow it instead of submitting another:\n%s\n' "$active" >&2
    exit 1
fi
bash -n slurm/sta2_compact_validation_b200.slurm
sam-balance
sam-quote sbatch --export=ALL slurm/sta2_compact_validation_b200.slurm | tee "$preparation/quote.txt"
sbatch --wait --export=ALL slurm/sta2_compact_validation_b200.slurm
printf 'PASS: validation job completed and shared artifacts passed verification.\n'
