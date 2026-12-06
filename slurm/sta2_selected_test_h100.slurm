#!/bin/bash -l
#SBATCH --job-name=sta2-selected-test-h100
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/sta2-selected-test-h100-%j.out
set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
module load "${STA2_SELECTED_CLUSTER_MODULE:-cluster/wice/gpu_h100}"
gpus="${STA2_SELECTED_GPUS:-1}"
case "$gpus" in 1|2) ;; *) printf 'Expected one or two inference workers\n' >&2; exit 2 ;; esac
gpu="${STA2_SELECTED_GPU:-h100}"
python=/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python
experiment=results/sta2/selected-action-test-62771307
prep="$experiment/preparation"
test -s "$prep/quote-$gpu.txt"
test -s "$prep/balance.txt"
exec 9>"$experiment/inference.lock"
flock -n 9 || { printf 'Another selected test job is active; stopping duplicate.\n' >&2; exit 1; }
"$python" scripts/sta2_selected_test.py check
output="$experiment/inference-$SLURM_JOB_ID"
test ! -e "$output"
mkdir -p "$output"
cp "$prep/preflight.json" "$output/preflight.json"
cp "$prep/quote-$gpu.txt" "$output/quote.txt"
cp "$prep/balance.txt" "$output/balance.txt"
cp results/sta2/reference-compact-20261206/final-recipe-02pp.json "$output/validation-selection.json"
git rev-parse HEAD > "$output/source-commit.txt"
sha256sum "${BASH_SOURCE[@]}" scripts/{evaluate_sta2,export_sta2,sta2_selected_test}.py \
  src/sta2/{artifacts,action_scoring,evaluation}.py > "$output/source.sha256"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_TRES_PER_TASK
nvidia-smi --query-gpu=index,name,memory.total --format=csv
srun --ntasks=1 --export=ALL "$python" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$gpus" scripts/evaluate_sta2.py \
  --split test --retain-action-logits --batch-size 1 --workers 2 \
  --checkpoint results/sta2/full-h100-62771307/checkpoints/best.pt \
  --backbone-checkpoint /data/leuven/397/vsc39706/sta2/checkpoints/vjepa2_1_vitG_384.pt \
  --backbone-config configs/sta2/data_backbone.yaml \
  --annotations data/raw/EPIC_100_train.csv \
  --train-split data/processed/EPIC_100_train_participant_split.csv \
  --validation-split data/processed/EPIC_100_validation_participant_split.csv \
  --raw-dir /scratch/leuven/397/vsc39706/epic_sta/raw_fixed \
  --metadata /scratch/leuven/397/vsc39706/epic_sta/sta2_test_timelines_62771307/manifest.json \
  --events data/raw/EPIC_100_test.csv --output-dir "$output/verified"
# CPU-only export uses the frozen validation evidence, verifies reload/coverage,
# and validates all 100 action pairs per row before producing submission_sta.pt.
"$python" scripts/sta2_selected_test.py export --run-dir "$output"
printf 'Finished selected STA inference/export: %s/submission_sta.pt\n' "$output"
