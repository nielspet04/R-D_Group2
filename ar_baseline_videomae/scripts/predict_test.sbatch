#!/bin/bash
# Predict the hidden test events with a trained run (for the Codabench submission).
# Usage (sbatch options BEFORE the script name):
#   sbatch --partition=gpu_a100_debug --time=01:00:00 --cpus-per-task=8 --mem=32G \
#       scripts/predict_test.sbatch <run_name> <path/to/EPIC_100_test.csv> [eval_crops]
# Passing 1 or 3 crops writes a separate test run keyed by the Slurm job ID.
#
#SBATCH --job-name=ar_test
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log

set -euo pipefail

source /data/leuven/394/vsc39410/miniconda3/etc/profile.d/conda.sh
conda activate rd_lab

export HF_HOME=$VSC_DATA/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

REPO=${AR_REPO:-/data/leuven/394/vsc39410/epic-kitchens/R-D_Group2}
AR="$REPO/ar_baseline_videomae"
RUN=${1:?usage: sbatch scripts/predict_test.sbatch <run_name> <test_csv> [eval_crops]}
TEST_CSV=${2:?usage: sbatch scripts/predict_test.sbatch <run_name> <test_csv> [eval_crops]}
CROPS=${3:-1}
CKPT="$VSC_SCRATCH/runs/$RUN/best.pt"
OUT="$VSC_SCRATCH/runs/${RUN}_test"
if (( $# >= 3 )); then
    OUT="${OUT}_${CROPS}crop_${SLURM_JOB_ID}"
fi
[ -f "$CKPT" ] || { echo "no checkpoint at $CKPT"; exit 1; }
[ -f "$TEST_CSV" ] || { echo "test csv not found: $TEST_CSV"; exit 1; }
sha256sum "$CKPT" "$TEST_CSV"
mkdir -p "$OUT"

cd "$AR"
# no --skip_missing: a missing video must be an error, otherwise events would be missing in the submission
python -m src.ar.train --eval_only --export --eval_crops "$CROPS" \
  --ckpt "$CKPT" --out_dir "$OUT" --val_csv "$TEST_CSV" \
  --video_root "$VSC_SCRATCH/epic-kitchens/videos_640x360" \
  --batch_size 8 --workers "$SLURM_CPUS_PER_TASK" 2>&1 | tee "$OUT/predict.log"

if grep -q "decode failed" "$OUT/predict.log"; then
  echo "ERROR: some clips could not be decoded (they would get empty frames) - check $OUT/predict.log"
  exit 1
fi
echo "OK: $OUT/val_logits.npz (elapsed ${SECONDS}s)"
