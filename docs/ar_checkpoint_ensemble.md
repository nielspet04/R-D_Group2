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
git fetch origin codex/ar-ensemble
git switch --track origin/codex/ar-ensemble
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
