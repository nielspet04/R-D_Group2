# Selected STA test inference and advanced export

The frozen recipe is the original four-block epoch-5 checkpoint, with 50% normalized
verb/noun pair scores and 50% action-classifier probabilities. It achieved 9.65390922%
validation Action MT5R, exceeding the strongest basic blend by 0.34494373 percentage
points and passing participant-held-out robustness. Selection evidence is
`results/sta2/reference-compact-20261206/final-recipe-02pp.json` on vsc39706.

Run these commands yourself in the existing **vsc39706 VSC Bash terminal**:

```bash
cd /data/leuven/397/vsc39706/R-D_Group2
git status --short --branch
git pull --ff-only origin STA2_dev
bash scripts/prepare_sta2_selected_test.sh 04:00:00 h100
```

Preparation submits nothing. It checks the checkpoint, training splits, backbone,
promoted selection evidence and its source hashes, course CSV, existing test audit,
media/timelines, and legal observations. It searches for reusable test predictions
with retained action logits and independent reload verification. The existing basic
test artifact cannot supply the selected action-classifier scores. Preparation
refuses duplicate selected-test jobs and records the balance, queue and live quote.

The default request is **one H100, 16 CPUs, 128000 MiB RAM, four hours**. Four hours
is an initial allocation cap, not a measured runtime forecast. Both independent
inference passes and the final CPU export must finish within that allocation.
Check actual campaign spending plus pending requests and this quote against the
remaining campaign/inference budget before submitting the identical request:

```bash
sbatch --time=04:00:00 slurm/sta2_selected_test_h100.slurm
```

Alternatively, quote **two A100s**, with the same CPUs, RAM and initial time cap:

```bash
bash scripts/prepare_sta2_selected_test.sh 04:00:00 a100
# Only after checking that quote and budget:
sbatch --time=04:00:00 slurm/sta2_selected_test_a100.slurm
```

Quote again if changing walltime; use that exact duration in `sbatch`. Launch one
hardware option. Neither preparation nor Codex submits, trains, or uploads anything.
The inference lock prevents simultaneous copies across both partitions. Input,
selection-evidence or relevant source changes after preparation stop the job.

The job evaluates the existing course `data/raw/EPIC_100_test.csv` with
`--split test --retain-action-logits --batch-size 1 --workers 2`. The evaluator
performs two independent inference passes; source checkpoints remain frozen.
The test timing audit remains
`/scratch/leuven/397/vsc39706/epic_sta/sta2_test_timelines_62771307/manifest.json`.
The export stage requires all **9,668 test events**, **28 prior fallbacks**, zero
video errors, retained action logits and successful reload verification. A failure
stops export for investigation. Advanced export binds weight 0.5 to the copied
validation evidence, retains both marginals, emits exactly 100 action scores per
event, verifies serialization and records provenance and checksums.

Monitor the real job ID returned by `sbatch`:

```bash
J=REPLACE_WITH_JOB_ID
squeue -M wice -j "$J" -o '%i %j %P %T %M %l %R'
tail -n 40 "logs/sta2-selected-test-h100-$J.out"
sacct -M wice -j "$J" -X --format=JobID,State,Elapsed,Timelimit,AllocTRES,ExitCode
```

For A100 use `logs/sta2-selected-test-a100-$J.out`. Require `COMPLETED`, `0:0`,
`PASS independent reload`, and the final advanced-export success message.
Outputs stay under:

```text
results/sta2/selected-action-test-62771307/inference-<JOB_ID>/
    verified/predictions.pt
    verified/metrics.json
    validation-selection.json
    preflight.json
    submission_sta.pt
    submission_sta.pt.provenance.json
    SHA256SUMS
```

The export is STA only. Use the existing combined-submission validator with the
selected AR `submission.pt` and the same complete course CSV when packaging the
course submission. Keep the prior submission and all selection evidence intact.
