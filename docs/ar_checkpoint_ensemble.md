# Action Recognition checkpoint ensemble on VSC

Run this workflow from the account with the trained AR checkpoints. Use the same
checkpoint files for validation and hidden-test inference. Start with
`exp_aug_strong` and `exp_attn` and include `ar_videomae_full` if its
checkpoint is available. The comparison can also run with just
`exp_aug_strong` and `ar_videomae_full`.

## Validate using the existing checkpoints

In an AR checkout on VSC, fetch the branch and switch to it. The Slurm
launchers use the checkout set in `AR_REPO` and the team's existing video and
Conda paths.

```bash
git fetch origin
git switch ar-ensemble
REPO="$PWD"
export AR_REPO="$REPO"
cd "$REPO/ar_baseline_videomae"
conda activate rd_lab
RUNS="$VSC_SCRATCH/runs"
REVIEW="$VSC_SCRATCH/ar-ensemble/validation"
VAL="$REPO/data/processed/EPIC_100_validation_participant_split.csv"
```

For any run without `$RUNS/<run>/val_logits.npz` from its current `best.pt`,
submit its existing validation job. This command recovers the attention run
logits.

```bash
sbatch scripts/eval_ar.sbatch exp_attn
```

Check that each needed job succeeded and its log has no `decode failed`
warnings. Record the SHA-256 of each `best.pt` used so the same files can be
identified for test inference. Keep the validation logits and test logits in
their separate run folders.

```bash
python scripts/ensemble_ar.py compare --events "$VAL" --out-dir "$REVIEW" \
    --run "exp_aug_strong=$RUNS/exp_aug_strong/val_logits.npz" \
    --run "exp_attn=$RUNS/exp_attn/val_logits.npz" \
    --run "ar_videomae_full=$RUNS/ar_videomae_full/val_logits.npz"
cat "$REVIEW/recipe.json"
```

Omit any unavailable optional run from the command. The comparison uses the
same labelled event table for each candidate and writes `comparison.json`
with overall and per-participant results. It chooses the highest Action Top-1,
preferring fewer checkpoints if scores tie. Check the participant results and
the gap to the best single checkpoint before using the recipe. A tied or
weaker ensemble can leave a single checkpoint as the winner.

`mean_joint` averages each model's verb–noun probability products.
`reciprocal_rank` combines the models' five best actions and fills the
remaining output pairs from the mean joint distribution. Both average the
verb and noun probability vectors separately for the marginal metrics.
`validation.pt` is reloaded and checked against the selected validation
result before the command writes `recipe.json`.

## Export the selected recipe on hidden test

Set `COURSE_TEST` to the absolute path of the unlabeled course CSV. Inspect
`recipe.json` and submit `predict_test.sbatch` for each selected run missing a
verified test export from the same checkpoint and course CSV. These commands
cover the case where the first two runs won and both need test logits.

```bash
sbatch scripts/predict_test.sbatch exp_aug_strong "$COURSE_TEST"
sbatch scripts/predict_test.sbatch exp_attn "$COURSE_TEST"
```

After the jobs succeed, read the run list from the recipe and export.

```bash
mapfile -t SELECTED < <(python -c 'import json, sys; print(*json.load(open(sys.argv[1]))["runs"], sep="\n")' "$REVIEW/recipe.json")
ARGS=()
for run in "${SELECTED[@]}"; do
    ARGS+=(--run "$run=$RUNS/${run}_test/val_logits.npz")
done
AR_FILE="$VSC_SCRATCH/ar-ensemble/submission.pt"
python scripts/ensemble_ar.py export --events "$COURSE_TEST" \
    --recipe "$REVIEW/recipe.json" --out "$AR_FILE" "${ARGS[@]}"
```

If Zoe only has AR on VSC, transfer the new `submission.pt`, `recipe.json`,
and `comparison.json` to the teammate with the verified STA file. On a
machine with both files and the course test CSV, set `STA_FILE` to the STA
payload that scored 13.98 and `ZIP_FILE` to a new archive path. Run the
combined validator from a checkout of this repository.

```bash
python scripts/validate_codabench_bundle.py "$COURSE_TEST" "$AR_FILE" "$STA_FILE" "$ZIP_FILE"
```

## Test three crops on the selected ensemble

The selected center-only recipe uses `exp_aug_strong` and `exp_attn` with
`mean_joint` and scored 30.55% Action Top-1 on the participant split. This
experiment changes only the views of `exp_aug_strong`. Start from the VSC
checkout and variables in the validation section above.

Run a short three-crop timing job before sizing the full allocations.

```bash
sbatch scripts/eval_ar.sbatch exp_aug_strong 3 256
```

Use the timing job's elapsed time to set the full job's wall time with
`sbatch --time=HH:MM:SS`. After the smoke test succeeds, run both modes on
the entire split. The following commands capture the job IDs and use the
launcher's default wall time.

```bash
CENTER_JOB=$(sbatch --parsable scripts/eval_ar.sbatch exp_aug_strong 1)
THREE_JOB=$(sbatch --parsable scripts/eval_ar.sbatch exp_aug_strong 3)
CENTER_JOB=${CENTER_JOB%%;*}
THREE_JOB=${THREE_JOB%%;*}
```

After both jobs succeed, check their checkpoint hashes and confirm both used
the same `best.pt`. Reuse the center-only `exp_attn` validation scores from
the ensemble run, with their original checkpoint. The comparison checks IDs
and labels, reports overall and per-participant Top-1, and selects three
crops if the ensemble gains at least 0.3 percentage points and still gains
after excluding the largest validation participant.

```bash
CROP_REVIEW="$VSC_SCRATCH/ar-ensemble/three-crop-$THREE_JOB"
python scripts/ensemble_ar.py compare-crops --events "$VAL" --out-dir "$CROP_REVIEW" \
    --center "$RUNS/exp_aug_strong_val_1crop_$CENTER_JOB/val_logits.npz" \
    --three-crop "$RUNS/exp_aug_strong_val_3crop_$THREE_JOB/val_logits.npz" \
    --attention "$RUNS/exp_attn/val_logits.npz"
cat "$CROP_REVIEW/recipe.json"
```

If the recipe selects one crop for `exp_aug_strong`, use the existing
ensemble submission. If it selects three, run hidden-test inference with the
same checkpoint and reuse the verified center-only `exp_attn` test scores
from the same course CSV. Size the test allocation using the measured
validation job time.

```bash
TEST_JOB=$(sbatch --parsable scripts/predict_test.sbatch exp_aug_strong "$COURSE_TEST" 3)
TEST_JOB=${TEST_JOB%%;*}
```

After the test job succeeds, match its checkpoint hash against the three-crop
validation job and its course CSV hash against `exp_attn` test inference.
Export using the selected recipe.

```bash
AR_FILE="$CROP_REVIEW/submission.pt"
python scripts/ensemble_ar.py export --events "$COURSE_TEST" \
    --recipe "$CROP_REVIEW/recipe.json" --out "$AR_FILE" \
    --run "exp_aug_strong=$RUNS/exp_aug_strong_test_3crop_$TEST_JOB/val_logits.npz" \
    --run "exp_attn=$RUNS/exp_attn_test/val_logits.npz"
```

Use the combined validator above with a new ZIP path and the STA payload
from the submission that scored 13.98. Compare its SHA-256 with the
`submission_sta.pt` entry in that archive before packaging.

## Compare center-only checkpoint weights

Use the saved center-only validation logits from the ensemble that scored
30.55% Action Top-1 on validation and 42.27% on Codabench. The comparison
evaluates 50/50, 60/40, and 40/60, with `exp_aug_strong` listed first.
The weights apply to each checkpoint's joint action scores and to the
separate verb and noun scores. The script selects an unequal weight only
if it beats 50/50 both overall and after omitting the participant with the
largest net increase in correct actions. See `comparison.json` for the
overall and per-participant results.

From the AR checkout with `rd_lab` active, set `VAL` and `RUNS` as in the
validation section above and run the comparison on CPU.

```bash
WEIGHT_REVIEW="$VSC_SCRATCH/ar-ensemble/weights"
python scripts/ensemble_ar.py compare-weights --events "$VAL" --out-dir "$WEIGHT_REVIEW" \
    --run "exp_aug_strong=$RUNS/exp_aug_strong/val_logits.npz" \
    --run "exp_attn=$RUNS/exp_attn/val_logits.npz"
cat "$WEIGHT_REVIEW/recipe.json"
```

If the recipe selects 50/50, use the existing submission. If it selects
unequal weights, set `COURSE_TEST` to the unlabeled course CSV and export
from the center-only test logits already used for the 42.27% ensemble.
The export validates event coverage and replays the saved weights on CPU.

```bash
AR_FILE="$WEIGHT_REVIEW/submission.pt"
python scripts/ensemble_ar.py export --events "$COURSE_TEST" \
    --recipe "$WEIGHT_REVIEW/recipe.json" --out "$AR_FILE" \
    --run "exp_aug_strong=$RUNS/exp_aug_strong_test/val_logits.npz" \
    --run "exp_attn=$RUNS/exp_attn_test/val_logits.npz"
```

Use the combined validator with the verified STA payload and a new ZIP
path. Keep `recipe.json` and `comparison.json` with the AR export.
