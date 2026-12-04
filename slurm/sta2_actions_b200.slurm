#!/bin/bash -l
#SBATCH --job-name=sta2-actions-b200-62771307
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/sta2-actions-b200-62771307-%j.out
set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
export STA2_ACTION_CLUSTER_MODULE=cluster/mindwell/gpu_b200
export STA2_ACTION_GPUS=1
export STA2_ACTION_QUOTE_FILE=results/sta2/action-scores-62771307/preparation/quote-b200.txt
export STA2_ACTION_PYTHON="${STA2_ACTION_PYTHON:-/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python}"

# Check evidence before spending time on CUDA initialization. The shared helper
# subsequently checks frozen hashes, takes the inference lock and saves evidence.
test -s "$STA2_ACTION_QUOTE_FILE"
test -s results/sta2/action-scores-62771307/preparation/balance.txt
test -s results/sta2/action-scores-62771307/preparation/preflight.json
test -x "$STA2_ACTION_PYTHON"
module load "$STA2_ACTION_CLUSTER_MODULE"
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_TRES_PER_TASK

# Run on the allocated compute node, not on the login node. Blackwell needs a
# compatible PyTorch/CUDA build. Do not silently change precision or offload.
srun --ntasks=1 --export=ALL "$STA2_ACTION_PYTHON" - <<'PY'
from pathlib import Path
import torch
import torch.nn.functional as F

for path in (
    "/scratch/leuven/397/vsc39706/epic_sta/raw_fixed",
    "/scratch/leuven/397/vsc39706/epic_sta/sta2_timelines_local/manifest.json",
    "/data/leuven/397/vsc39706/sta2/checkpoints/vjepa2_1_vitG_384.pt",
):
    if not Path(path).exists():
        raise RuntimeError(f"Input unavailable on Mindwell compute node: {path}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Expected exactly one visible CUDA GPU")
name = torch.cuda.get_device_name(0)
print(f"PyTorch={torch.__version__} CUDA={torch.version.cuda} GPU={name}", flush=True)
print(f"Capability={torch.cuda.get_device_capability(0)} architectures={torch.cuda.get_arch_list()}", flush=True)
if "B200" not in name.upper():
    raise RuntimeError(f"Expected a B200, got {name}")
if not torch.cuda.is_bf16_supported():
    raise RuntimeError("BF16 is required by the frozen evaluation configuration")
try:
    with torch.inference_mode():
        x = torch.ones((1, 2, 32, 64), device="cuda", dtype=torch.bfloat16)
        outputs = (x @ x.transpose(-2, -1), F.scaled_dot_product_attention(x, x, x))
        if not all(torch.isfinite(value).all().item() for value in outputs):
            raise RuntimeError("Non-finite CUDA smoke-test output")
        torch.cuda.synchronize()
except Exception as exc:
    raise RuntimeError(
        "B200 CUDA/BF16 smoke test failed. Use a separate compatible environment "
        "via STA2_ACTION_PYTHON; preserve the existing team environment."
    ) from exc
print("PASS B200 CUDA/BF16 smoke test and compute-node input visibility", flush=True)
PY

# Slurm reads only this wrapper's directives; retain the shared two-pass
# validation workflow, frozen checkpoint, action logits and duplicate lock.
source slurm/sta2_actions_a100.slurm
