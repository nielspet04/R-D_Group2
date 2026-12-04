#!/bin/bash -l
#SBATCH --job-name=sta2-actions-62771307
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/sta2-actions-62771307-%j.out
set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
module load "${STA2_ACTION_CLUSTER_MODULE:-cluster/wice/gpu_a100}"
STA2_ACTION_GPUS="${STA2_ACTION_GPUS:-2}"
case "$STA2_ACTION_GPUS" in
  1|2) ;;
  *) printf 'STA2_ACTION_GPUS must be 1 or 2\n' >&2; exit 2 ;;
esac
STA2_PYTHON="${STA2_ACTION_PYTHON:-/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python}"
experiment=results/sta2/action-scores-62771307
quote_file="${STA2_ACTION_QUOTE_FILE:-$experiment/preparation/quote.txt}"
test -s "$quote_file"
test -s "$experiment/preparation/balance.txt"
exec 9>"$experiment/inference.lock"
flock -n 9 || { printf 'Another action inference is active; stopping duplicate.\n' >&2; exit 1; }
"$STA2_PYTHON" - "$experiment/preparation/preflight.json" <<'PY'
import json, sys
from pathlib import Path
from src.sta2.data import sha256_file
from scripts.compare_sta2_actions import EXPECTED_CHECKPOINT
report = json.loads(Path(sys.argv[1]).read_text())
if report.get("preflight_passed") is not True or report.get("reusable_predictions"):
    raise ValueError("Need passing CPU preflight and no reusable rich artifact")
identity = report["identity"]
checks = {
    "results/sta2/full-h100-62771307/checkpoints/best.pt": EXPECTED_CHECKPOINT,
    "configs/sta2/data_backbone.yaml": identity["inference_inputs"]["backbone_config_sha256"],
    "/scratch/leuven/397/vsc39706/epic_sta/sta2_timelines_local/manifest.json": identity["inference_inputs"]["timing_manifest_sha256"],
    "data/raw/EPIC_100_train.csv": identity["split_hashes"]["annotations"],
    "data/processed/EPIC_100_train_participant_split.csv": identity["split_hashes"]["train_split"],
    "data/processed/EPIC_100_validation_participant_split.csv": identity["split_hashes"]["validation_split"],
}
for path, digest in checks.items():
    if sha256_file(path) != digest:
        raise ValueError(f"Input changed since CPU preflight: {path}")
print("PASS frozen inputs; evaluator will recheck backbone and independent reloads", flush=True)
PY
output="$experiment/inference-$SLURM_JOB_ID"
test ! -e "$output"
mkdir -p "$output"
cp "$experiment/preparation/"{preflight.json,balance.txt} "$output/"
cp "$quote_file" "$output/quote.txt"
git rev-parse HEAD > "$output/source-commit.txt"
sha256sum "${BASH_SOURCE[@]}" scripts/evaluate_sta2.py src/sta2/{evaluation,artifacts,action_scoring}.py \
  > "$output/source.sha256"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_TRES_PER_TASK
srun --ntasks=1 --export=ALL "$STA2_PYTHON" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$STA2_ACTION_GPUS" scripts/evaluate_sta2.py \
  --split validation --retain-action-logits \
  --checkpoint results/sta2/full-h100-62771307/checkpoints/best.pt \
  --backbone-checkpoint /data/leuven/397/vsc39706/sta2/checkpoints/vjepa2_1_vitG_384.pt \
  --backbone-config configs/sta2/data_backbone.yaml \
  --annotations data/raw/EPIC_100_train.csv \
  --train-split data/processed/EPIC_100_train_participant_split.csv \
  --validation-split data/processed/EPIC_100_validation_participant_split.csv \
  --raw-dir /scratch/leuven/397/vsc39706/epic_sta/raw_fixed \
  --metadata /scratch/leuven/397/vsc39706/epic_sta/sta2_timelines_local/manifest.json \
  --output-dir "$output/verified"
printf 'Two passes completed. Release allocation; compare on CPU using:\n'
printf '%s scripts/compare_sta2_actions.py --predictions %s/verified/predictions.pt --output %s/comparison.json\n' \
  "$STA2_PYTHON" "$output" "$output"
