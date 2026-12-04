#!/bin/bash -l
# CPU preflight and live quote only. Never submits or allocates a GPU.
set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
STA2_PYTHON=/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python
experiment=results/sta2/action-scores-62771307
walltime="${1:-04:00:00}"
gpu="${2:-a100}"
case "$gpu" in
  a100) quote_file="$experiment/preparation/quote.txt" ;;
  h100) quote_file="$experiment/preparation/quote-h100.txt" ;;
  *) printf 'Usage: bash scripts/prepare_sta2_actions.sh [walltime] [a100|h100]\n' >&2; exit 2 ;;
esac
launcher="slurm/sta2_actions_${gpu}.slurm"
mkdir -p "$experiment/preparation" logs
test -x "$STA2_PYTHON"
bash -n slurm/sta2_actions_a100.slurm
bash -n "$launcher"
"$STA2_PYTHON" scripts/compare_sta2_actions.py --discover \
  | tee "$experiment/preparation/preflight.log"
if "$STA2_PYTHON" -c 'import json,sys; sys.exit(not bool(json.load(open(sys.argv[1]))["reusable_predictions"]))' \
  "$experiment/preparation/preflight.json"; then
  printf 'Reuse a printed artifact; run CPU comparison. No GPU quote needed.\n'
  exit 0
fi
sam-balance | tee "$experiment/preparation/balance.txt"
squeue -M wice -u "$USER" -o '%i %j %P %T %M %l %R' \
  | tee "$experiment/preparation/queue.txt"
duplicates=$(squeue -M wice -h -n sta2-actions-62771307,sta2-actions-h100-62771307 -o '%i %u %T')
if [[ -n "$duplicates" ]]; then
  printf 'Existing action inference job; follow it instead of submitting another:\n%s\n' "$duplicates"
  exit 1
fi
sam-quote sbatch --time="$walltime" "$launcher" \
  | tee "$quote_file"
printf 'No job submitted. Check settled campaign spending + pending quotes + this quote against 3M,\n'
printf 'and remaining inference allowance (200k planned), plus shared sam-balance. Check the other account.\n'
printf 'After that check only, submit the identical request:\n'
printf 'sbatch --time=%s %s\n' "$walltime" "$launcher"
