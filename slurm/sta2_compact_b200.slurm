#!/bin/bash -l

#SBATCH --job-name=sta2-compact-b200
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000M
#SBATCH --time=12:00:00
#SBATCH --output=logs/sta2-compact-b200-%j.out

set -Eeuo pipefail
cd "$VSC_DATA/R-D_Group2"

if (( $# )); then
    printf 'Use STA2_B200_* environment variables; positional overrides are disabled.\n' >&2
    exit 2
fi
if [[ "${SLURM_JOB_PARTITION:-}" != gpu_b200 ]]; then
    printf 'Run this wrapper in a Mindwell gpu_b200 allocation.\n' >&2
    exit 2
fi
: "${VSC_SCRATCH_GPFS1:?Mindwell GPFS scratch must be available}"

export STA2_GPUS=1
export STA2_CLUSTER_MODULE="${STA2_B200_CLUSTER_MODULE:-cluster/mindwell/gpu_b200}"
export STA2_TRAIN_CONFIG=configs/sta2/compact_b200.yaml
export STA2_RAW_DIR="$VSC_SCRATCH_GPFS1/epic_sta/raw_fixed"
export STA2_METADATA_DIR="${STA2_B200_METADATA_DIR:-$VSC_SCRATCH_GPFS1/epic_sta/sta2_timelines_local}"
export STA2_CHECKPOINT="$VSC_DATA/sta2/checkpoints/vjepa2_1_vitG_384.pt"
export STA2_CONDA_ROOT="$VSC_DATA/miniconda3"
export STA2_CONDA_ENV="$VSC_DATA/miniconda3/envs/rd_sta2_b200"
unset STA2_TRAIN_PRECISION

# A successful import/device query alone does not prove Blackwell kernels work.
module load "$STA2_CLUSTER_MODULE"
source "$STA2_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$STA2_CONDA_ENV"
nvidia-smi
"$STA2_CONDA_ENV/bin/python" - <<'PY'
import torch
from torch.nn import functional as F

print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda, flush=True)
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, "This wrapper requires exactly one GPU"
properties = torch.cuda.get_device_properties(0)
print("GPU:", properties.name, "bytes:", properties.total_memory, flush=True)
print("Capability:", torch.cuda.get_device_capability(), "compiled arches:", torch.cuda.get_arch_list(), flush=True)
assert "B200" in properties.name, "Expected a B200"
assert torch.cuda.is_bf16_supported(), "BF16 unavailable"
assert tuple(map(int, torch.version.cuda.split(".")[:2])) >= (12, 8), "Use a Blackwell-compatible CUDA build"
torch.manual_seed(42)
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
(x @ x.T).float().square().mean().backward()
assert torch.isfinite(x.grad).all().item(), "Nonfinite matrix-multiply gradients"
q = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
F.scaled_dot_product_attention(q, q, q).float().square().mean().backward()
torch.cuda.synchronize()
assert torch.isfinite(q.grad).all().item(), "Nonfinite attention gradients"
print("PASS: B200 BF16 matrix multiply and attention forward/backward. Full-model memory is checked by the timing run.", flush=True)
PY

case "${STA2_B200_CHECK_ONLY:-0}" in
    1) exit 0 ;;
    0) ;;
    *) printf 'STA2_B200_CHECK_ONLY must be 0 or 1.\n' >&2; exit 2 ;;
esac

resume_args=()
timing_args=()
patience_args=()
if [[ -n "${STA2_B200_EARLY_STOPPING_PATIENCE:-}" ]]; then
    if [[ ! "$STA2_B200_EARLY_STOPPING_PATIENCE" =~ ^[1-9][0-9]*$ ]]; then
        printf 'STA2_B200_EARLY_STOPPING_PATIENCE must be a positive integer.\n' >&2
        exit 2
    fi
    patience_args=(--early-stopping-patience "$STA2_B200_EARLY_STOPPING_PATIENCE")
fi
if [[ -n "${STA2_B200_STOP_AFTER_EPOCH:-}" ]]; then
    if [[ ! "$STA2_B200_STOP_AFTER_EPOCH" =~ ^[1-9][0-9]*$ ]]; then
        printf 'STA2_B200_STOP_AFTER_EPOCH must be a positive absolute epoch.\n' >&2
        exit 2
    fi
    if [[ ( "$STA2_B200_STOP_AFTER_EPOCH" == 1 && -n "${STA2_B200_RESUME_RUN:-}" ) ||
          ( "$STA2_B200_STOP_AFTER_EPOCH" != 1 && -z "${STA2_B200_RESUME_RUN:-}" ) ]]; then
        printf 'Use stop epoch 1 for a fresh timing run, or a later epoch with an explicit B200 resume.\n' >&2
        exit 2
    fi
    timing_args=(--stop-after-epoch "$STA2_B200_STOP_AFTER_EPOCH")
fi
if [[ -n "${STA2_B200_RESUME_RUN:-}" ]]; then
    output_dir="$STA2_B200_RESUME_RUN"
    case "$output_dir" in
        results/sta2/compact-b200-*) ;;
        *) printf 'Resume only a run created by this B200 wrapper.\n' >&2; exit 2 ;;
    esac
    test -s "$output_dir/checkpoints/last.pt"
    test -s "$output_dir/history.json"
    resume_args=(--resume "$output_dir/checkpoints/last.pt")
else
    output_dir="results/sta2/compact-b200-$SLURM_JOB_ID"
    if [[ -e "$output_dir" ]]; then
        printf 'Output already exists; use STA2_B200_RESUME_RUN: %s\n' "$output_dir" >&2
        exit 2
    fi
fi

source slurm/sta2_train.slurm \
    --backbone-config configs/sta2/data_backbone.yaml \
    --backbone-checkpoint "$STA2_CHECKPOINT" \
    --raw-dir "$STA2_RAW_DIR" \
    --metadata "$STA2_METADATA_DIR/manifest.json" \
    --annotations data/raw/EPIC_100_train.csv \
    --train-split data/processed/EPIC_100_train_participant_split.csv \
    --validation-split data/processed/EPIC_100_validation_participant_split.csv \
    --output-dir "$output_dir" \
    --require-complete-metadata \
    ${timing_args[@]+"${timing_args[@]}"} \
    ${patience_args[@]+"${patience_args[@]}"} \
    ${resume_args[@]+"${resume_args[@]}"}
