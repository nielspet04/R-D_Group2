#!/bin/bash -l
#SBATCH --job-name=sta2-selected-test-a100
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/sta2-selected-test-a100-%j.out
set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
export STA2_SELECTED_CLUSTER_MODULE=cluster/wice/gpu_a100
export STA2_SELECTED_GPUS=2
export STA2_SELECTED_GPU=a100
# Slurm reads only the directives above; share inference and export checks.
source slurm/sta2_selected_test_h100.slurm
