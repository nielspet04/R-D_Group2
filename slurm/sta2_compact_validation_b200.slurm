#!/bin/bash -l
#SBATCH --job-name=sta2-cmp-val-b200
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/sta2-compact-validation-b200-%j.out

set -Eeuo pipefail
test "$(id -un)" = vsc39710
cd "$VSC_DATA/R-D_Group2"
module load cluster/mindwell/gpu_b200
source "$VSC_DATA/miniconda3/etc/profile.d/conda.sh"
conda activate "$VSC_DATA/miniconda3/envs/rd_sta2_b200"
sta2_python="$VSC_DATA/miniconda3/envs/rd_sta2_b200/bin/python"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
share="$VSC_SCRATCH_GPFS1/sta2-share-vsc39706"
mkdir -p "$share"
exec 9>"$share/compact-epoch2-validation.lock"
flock -n 9 || { printf 'Another compact validation job holds the publication lock.\n' >&2; exit 1; }
output="results/sta2/compact-validation-epoch2-$SLURM_JOB_ID"
test ! -e "$output"
mkdir -p "$output"
"$sta2_python" scripts/verify_sta2_compact_validation.py prepare --report "$output/preflight.json"
if "$sta2_python" - "$output/preflight.json" <<'PY'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["reusable"] else 1)
PY
then
    printf 'Verified shared predictions already exist; no inference needed.\n'
    exit 0
fi
"$sta2_python" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert "B200" in torch.cuda.get_device_name(0)
assert torch.cuda.is_bf16_supported()
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0), flush=True)
PY
git rev-parse HEAD > "$output/source-commit.txt"
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_TRES_PER_TASK
srun --ntasks=1 --export=ALL "$sta2_python" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node=1 scripts/evaluate_sta2.py \
    --split validation --batch-size 2 --workers 2 --retain-action-logits \
    --checkpoint results/sta2/handoffs/compact-11988986-20261206T112610359192Z/best.pt \
    --backbone-checkpoint "$VSC_DATA/sta2/checkpoints/vjepa2_1_vitG_384.pt" \
    --backbone-config configs/sta2/data_backbone.yaml \
    --raw-dir "$VSC_SCRATCH_GPFS1/epic_sta/raw_fixed" \
    --metadata "$VSC_SCRATCH_GPFS1/epic_sta/sta2_timelines_from_a100_62936500/manifest.json" \
    --annotations data/raw/EPIC_100_train.csv \
    --train-split data/processed/EPIC_100_train_participant_split.csv \
    --validation-split data/processed/EPIC_100_validation_participant_split.csv \
    --output-dir "$output/verified"
"$sta2_python" scripts/verify_sta2_compact_validation.py publish \
    --source-dir "$output/verified" --report "$output/publication.json"
