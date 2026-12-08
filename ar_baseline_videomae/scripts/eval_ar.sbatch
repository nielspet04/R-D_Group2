#!/bin/bash
# Usage: sbatch scripts/eval_ar.sbatch [run_name [eval_crops [max_events]]]
# Passing 1 or 3 crops writes a separate validation run keyed by the Slurm job ID.
#
#SBATCH --job-name=ar_eval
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
RUN=${1:-videomae_b_f16_seed1}
RUN_DIR="$VSC_SCRATCH/runs/$RUN"
OUT="$RUN_DIR"
OPTIONS=(--skip_missing)
if (( $# >= 2 )); then
    OUT="${RUN_DIR}_val_${2}crop_${SLURM_JOB_ID}"
    OPTIONS=(--eval_crops "$2" --max_val "${3:-0}")
    sha256sum "$RUN_DIR/best.pt"
fi
mkdir -p "$OUT"

cd "$AR"
python -m src.ar.train --eval_only --export --ckpt "$RUN_DIR/best.pt" \
  --val_csv "$REPO/data/processed/EPIC_100_validation_participant_split.csv" \
  --video_root "$VSC_SCRATCH/epic-kitchens/videos_640x360" \
  --out_dir "$OUT" --workers "$SLURM_CPUS_PER_TASK" "${OPTIONS[@]}" 2>&1 | tee "$OUT/eval.log"

if (( $# >= 2 )); then
    if grep -q "decode failed" "$OUT/eval.log"; then
        echo "ERROR: a validation clip could not be decoded. See $OUT/eval.log."
        exit 1
    fi
else
    mkdir -p "$AR/results/$RUN"
    cp "$OUT"/preds_val.csv "$OUT"/metrics_eval.json "$AR/results/$RUN/"
fi
echo "OK: $OUT/val_logits.npz (elapsed ${SECONDS}s)"
