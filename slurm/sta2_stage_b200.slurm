#!/bin/bash -l
# CPU-only transfer job; no GPU allocation.
#SBATCH --job-name=sta2-stage-b200
#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=mindwell
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4000M
#SBATCH --time=16:00:00
#SBATCH --output=logs/sta2-stage-b200-%j.out

set -Eeuo pipefail
cd "$VSC_DATA/R-D_Group2"
: "${VSC_SCRATCH_LUSTRE1:?Lustre scratch must be available}"
: "${VSC_SCRATCH_GPFS1:?GPFS scratch must be available}"
sta2_source_raw="$VSC_SCRATCH_LUSTRE1/epic_sta/raw_fixed"
sta2_source_metadata="${STA2_B200_SOURCE_METADATA_DIR:-$VSC_SCRATCH_LUSTRE1/epic_sta/sta2_timelines_local}"
sta2_target_raw="$VSC_SCRATCH_GPFS1/epic_sta/raw_fixed"
sta2_target_metadata="${STA2_B200_METADATA_DIR:-$VSC_SCRATCH_GPFS1/epic_sta/sta2_timelines_local}"

test -d "$sta2_source_raw"
test -s "$sta2_source_metadata/manifest.json"
test "$sta2_source_raw" != "$sta2_target_raw"
test "$sta2_source_metadata" != "$sta2_target_metadata"
mkdir -p "$sta2_target_raw" "$sta2_target_metadata"
rsync --version | sed -n '1p'
# Negative modify-window checks nanoseconds. The loader compares mtime_ns.
# No --delete: this operation never removes files from either filesystem.
rsync -rt --modify-window=-1 --info=progress2 "$sta2_source_raw/" "$sta2_target_raw/"
rsync -rt --modify-window=-1 --info=progress2 "$sta2_source_metadata/" "$sta2_target_metadata/"
# Refresh scratch access times without invalidating the audited mtimes.
find "$sta2_target_raw" "$sta2_target_metadata" -type f -exec touch -a {} +

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$VSC_DATA/miniconda3/envs/rd_sta2_b200/bin/python" \
    scripts/check_sta2_metadata.py \
    --metadata-dir "$sta2_target_metadata" --raw-dir "$sta2_target_raw"
printf 'PASS: GPFS staging and read-only timeline validation completed.\n'
