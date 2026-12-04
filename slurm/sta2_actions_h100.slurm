#!/bin/bash -l
#SBATCH --job-name=sta2-actions-h100-62771307
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/sta2-actions-h100-62771307-%j.out
set -euo pipefail
# Quote/preflight only: bash scripts/prepare_sta2_actions.sh 04:00:00 h100
# Submit this wrapper after the budget check and removal of pending duplicates.
cd /data/leuven/397/vsc39706/R-D_Group2
export STA2_ACTION_CLUSTER_MODULE=cluster/wice/gpu_h100
export STA2_ACTION_GPUS=1
export STA2_ACTION_QUOTE_FILE=results/sta2/action-scores-62771307/preparation/quote-h100.txt
# Slurm reads only the directives above. Share the verified validation workflow.
source slurm/sta2_actions_a100.slurm
