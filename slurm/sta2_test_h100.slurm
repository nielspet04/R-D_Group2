#!/bin/bash -l
#SBATCH --job-name=sta2-test-h100-62771307
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/sta2-test-h100-62771307-%j.out

set -euo pipefail
cd /data/leuven/397/vsc39706/R-D_Group2
export STA2_TEST_CLUSTER_MODULE=cluster/wice/gpu_h100
export STA2_TEST_GPUS=1
# Only the directives above apply. Reuse the same verified inference implementation.
source slurm/sta2_test_a100.slurm
