#!/bin/bash -l
# CPU preparation and live quote only. This never submits a job.
set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
python=/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python
walltime="${1:-04:00:00}"
gpu="${2:-h100}"
case "$gpu" in h100|a100) ;; *) printf 'Usage: bash scripts/prepare_sta2_selected_test.sh [walltime] [h100|a100]\n' >&2; exit 2 ;; esac
launcher="slurm/sta2_selected_test_$gpu.slurm"
experiment=results/sta2/selected-action-test-62771307
prep="$experiment/preparation"
mkdir -p "$prep" logs
test -x "$python"
exec 8>"$experiment/inference.lock"
flock -n 8 || { printf 'A selected test job is active; follow it instead.\n' >&2; exit 1; }
duplicates=$(squeue -M wice -h -n sta2-selected-test-h100,sta2-selected-test-a100 -o '%i %u %T')
if [[ -n "$duplicates" ]]; then
  printf 'Follow the existing selected test job instead:\n%s\n' "$duplicates"
  exit 1
fi
rm -f "$prep/quote-$gpu.txt"
bash -n slurm/sta2_selected_test_h100.slurm
bash -n slurm/sta2_selected_test_a100.slurm
"$python" -u scripts/sta2_selected_test.py prepare | tee "$prep/preflight.log"
if "$python" -c 'import json,sys; sys.exit(not bool(json.load(open(sys.argv[1]))["reusable_predictions"]))' "$prep/preflight.json"; then
  printf 'Reusable retained test predictions exist. Use the printed artifact and export on CPU; no new allocation needed.\n'
  exit 0
fi
sam-balance | tee "$prep/balance.txt"
squeue -M wice -u "$USER" -o '%i %j %P %T %M %l %R' | tee "$prep/queue.txt"
duplicates=$(squeue -M wice -h -n sta2-selected-test-h100,sta2-selected-test-a100 -o '%i %u %T')
if [[ -n "$duplicates" ]]; then
  printf 'Follow the existing selected test job instead:\n%s\n' "$duplicates"
  exit 1
fi
sam-quote sbatch --time="$walltime" "$launcher" | tee "$prep/quote-$gpu.txt"
printf 'No job submitted. Check settled campaign spending, pending quotes and this quote against the remaining budget.\n'
printf 'After the budget check, submit this same request:\n'
printf 'sbatch --time=%s %s\n' "$walltime" "$launcher"
