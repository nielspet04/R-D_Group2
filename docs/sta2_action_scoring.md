# Evaluate the original trained action classifier

This implements improvement 1 from `sta2_possible_improvements.md`. It evaluates
the original four-block epoch-5 checkpoint from job 62771307. It changes no head,
loss, training configuration, sampling boundary, or Niels training workflow.
The submitted baseline files stay in their original locations.

All commands below run in **your VSC Bash terminal**. Codex has no direct VSC
execution in this workflow. No real validation gain has been measured locally.

## 1. Pull, inspect existing artifacts, and quote

```bash
cd /data/leuven/397/vsc39706/R-D_Group2
git status --short --branch
test "$(git branch --show-current)" = STA2_dev
git pull --ff-only origin STA2_dev
bash scripts/prepare_sta2_actions.sh
```

Preserve local/team edits if Git reports a conflict or refuses the pull; do not
reset or stash Niels's changes blindly. The preparation script uses the confirmed
`/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python`, without Conda activation.
It does CPU checks and quotes, and submits nothing. Hashing the large backbone
can take several minutes.

It checks the exact original checkpoint SHA-256, backbone/configuration, training
and validation split hashes, 59,767/7,450 events, all six validation participants,
and the 488 events / 251 training-unseen action pairs. It verifies the development
timing manifest against training, audited raw media identities, timeline hashes,
and searches `results/sta2/**/predictions.pt` for verified richer artifacts.
The former 9,668-event test artifact has no retained logits and is ineligible.
No hidden-test inference is launched.

If the output includes **REUSE**, skip GPU submission and use that exact path in
the CPU command in step 3. Otherwise paste the preflight outcome, `sam-balance`,
queue, and live `sam-quote` output into this chat. Check settled campaign spending
plus quotes for pending work plus this request against the **3M campaign cap**,
the remaining **200k inference allowance**, and the shared project balance.
`sam-balance` alone is not a campaign spending ledger. Include both team accounts;
check with Niels that no copy is already queued/running. Follow an existing job.

The default quote is **two A100s, 16 CPU cores, 128000 MB, four hours**, covering
two complete inference passes. Four hours is an allocation limit, not a measured
runtime estimate. To change it, quote again with, for example,
`bash scripts/prepare_sta2_actions.sh 03:00:00`, and use the identical walltime at
submission. Do not copy an old quote or submit a second job while one is active.

Generated preparation evidence stays under
`results/sta2/action-scores-62771307/preparation/`:
`preflight.json`, `preflight.log`, `balance.txt`, `queue.txt`, and `quote.txt`.

## 2. Submit once, after the live quote and budget check pass

For the default four-hour quote only:

```bash
cd /data/leuven/397/vsc39706/R-D_Group2
sbatch --time=04:00:00 slurm/sta2_actions_a100.slurm
```

Record the actual job ID in `J` below. The launcher checks passing preflight,
frozen inputs, and absence of reusable predictions, locks against concurrent
copies, and saves the preflight, quote, balance, source commit, and source hashes.
It runs only validation inference, with `--retain-action-logits`. No training,
test inference, or upload is included.

```bash
J=REPLACE_WITH_ACTUAL_JOB_ID
squeue -M wice -j "$J" -o '%i %j %P %T %M %l %R'
tail -n 40 "logs/sta2-actions-62771307-$J.out"
sacct -M wice -j "$J" -X --format=JobID,State,Elapsed,Timelimit,AllocTRES,ExitCode
```

Require `COMPLETED`, `0:0`, `PASS independent reload`, and **7,450** validation
events. Inspect fallback/video-error counts and diagnose video errors before
selection. Preserve the log and settled charge alongside the quote. Outputs:

```text
results/sta2/action-scores-62771307/inference-<J>/verified/predictions.pt
results/sta2/action-scores-62771307/inference-<J>/verified/metrics.json
```

The allocation ends when the launcher exits. Run CPU comparison after it ends.

### One-H100 alternative

`slurm/sta2_actions_h100.slurm` uses one H100, 16 CPUs, 128000 MB and the same
four-hour cap. It shares the A100 workflow with the H100 module and one PyTorch
worker. The checkpoint, full validation set, two passes, fallback checks and
cross-partition inference lock are unchanged. Transfer the updated A100 helper
and H100 wrapper together before running this alternative.

To compare resource prices immediately using an existing VSC A100 script, this
command is **quote-only** and needs no new file:

```bash
sam-quote sbatch --partition=gpu_h100 --gpus-per-node=1 --time=04:00:00 \
  slurm/sta2_actions_a100.slurm
```

It quotes resource overrides only. For actual H100 execution use the new H100
wrapper, which also switches the module and worker count. After transferring it,
record its own live quote:

```bash
set -o pipefail
sam-quote sbatch slurm/sta2_actions_h100.slurm \
  | tee results/sta2/action-scores-62771307/preparation/quote-h100.txt
```

After the live quote and remaining budget check pass, and after confirming no
A100 or H100 copy is pending/running, the matching command is
`sbatch slurm/sta2_actions_h100.slurm`. No H100 allocation is authorized by merely
requesting a quote. Follow any existing running copy; do not launch both variants.
Node states alone do not predict the start time or inference runtime.

### One-B200 Mindwell alternative

`slurm/sta2_actions_b200.slurm` requests one B200 on Mindwell, 16 CPUs,
128000 MB and four hours. It shares the frozen two-pass validation workflow,
including the inference lock and independent reload verification. Transfer this
wrapper and the updated A100 helper together; no push is required by this step.
The A100 and H100 defaults are unchanged.

Before loading the backbone, the wrapper checks input visibility on the allocated
compute node and executes small BF16 matrix multiplication and attention kernels.
An incompatible PyTorch/CUDA build fails immediately; it does not install software
or change precision. A separate compatible environment can be selected with
`export STA2_ACTION_PYTHON=/actual/compatible/environment/bin/python` before
submission. Do not replace Niels's environment. This environment still needs all
project dependencies. Login-node path checks alone cannot prove compute access.

Mindwell uses `gpu_b200`; see the [VSC Mindwell guide](https://docs.vscentrum.be/leuven/mindwell_quick_start.html).
Its preferred scratch filesystem differs from wICE; see the
[VSC filesystem guide](https://docs.vscentrum.be/leuven/tier2_hardware/parallel_filesystems.html).
This launcher keeps the original audited input paths. If unavailable, it stops;
relocating inputs requires updating and rerunning the provenance preflight.

On VSC, refresh CPU preflight and record a live quote for the actual wrapper:

```bash
cd /data/leuven/397/vsc39706/R-D_Group2
set -o pipefail
mkdir -p results/sta2/action-scores-62771307/preparation logs
bash -n slurm/sta2_actions_b200.slurm
/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python scripts/compare_sta2_actions.py --discover \
  | tee results/sta2/action-scores-62771307/preparation/preflight.log
sam-balance | tee results/sta2/action-scores-62771307/preparation/balance.txt
sam-quote sbatch slurm/sta2_actions_b200.slurm \
  | tee results/sta2/action-scores-62771307/preparation/quote-b200.txt
squeue -M wice,mindwell -u "$USER" -o '%i %j %P %T %R'
```

If preflight finds a reusable artifact, compare it on CPU instead. Check the live
quote against the remaining campaign and inference budgets. Before submitting,
confirm no other copy is running and cancel any pending replacement target (for
example A100 job 63019162), then verify cancellation. This documentation does not
cancel or submit anything. Only after these checks, submit once:

```bash
sbatch slurm/sta2_actions_b200.slurm
```

Monitor with `squeue -M mindwell -j "$J"` and
`tail -n 40 "logs/sta2-actions-b200-62771307-$J.out"`. Require the B200 smoke-test
PASS as well as the normal independent reload PASS, 7,450 events and successful
job completion. Output paths and the CPU comparison command below are unchanged.
The 4 December resource-override quote was 116,640 credits; refresh the quote for
the actual wrapper before submission. No B200 runtime or model result is measured
locally.

## 3. Compare on CPU

For a new inference job, with `J` set to its actual ID:

```bash
cd /data/leuven/397/vsc39706/R-D_Group2
/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python scripts/compare_sta2_actions.py \
  --predictions "results/sta2/action-scores-62771307/inference-$J/verified/predictions.pt" \
  --output "results/sta2/action-scores-62771307/inference-$J/comparison.json"
```

For reuse, substitute the printed `REUSE` path. The default comparison is
**provisional** while the team's best basic recipe is unresolved. When verified
compact and fixed 50/50 basic-blend validation artifacts are available, rerun with:

```bash
# Add these to the same CPU comparison command, using actual complete artifacts:
--basic-candidate compact=/actual/compact/validation/predictions.pt \
--basic-candidate basic_blend=/actual/verified/basic-blend/predictions.pt \
--basic-comparators-complete
```

The original basic candidate is always included. Additional basic candidates
must match the complete event table, labels, allowed vocabulary, backbone and
training priors, and have independent reload verification. Declare completeness
only after all team-required basic candidates are supplied. Do not substitute
rounded dashboard metrics for prediction artifacts. If a blend artifact still
needs preparation, keep this result provisional until that work is verified.

Paste the printed four scorer results, selection, held-out improvement, and
`comparison.json` (or its relevant sections) into this chat. The report includes
Action/Verb/Noun MT5R, seen/unseen training-pair metrics, per-participant results,
status/fallback counts, full coverage, missing head-pair counts, and source hashes.
Verb and noun scores use the unchanged marginal outputs. Reported metrics use
the 0–1 scale; multiply by 100 for percentages.

The candidates are factored baseline, direct-head diagnostic, and combined direct
weights **0.25** and **0.50**. For combination, normalize the verb×noun product
over the complete allowed pair list, map softmax action logits by actual pair IDs
into that list, then mix. Never restrict the allowed list to training pairs.
Direct-head usable events with absent head labels count as misses; those events
remain in every denominator. Fallbacks always use verified training-prior
factored scores, independent of weight.

Selection uses unrounded Action MT5R. A combined candidate needs at least **0.005**
(0.5 percentage points) over the strongest available basic candidate. The
robustness check chooses 0.25 or 0.50 on five participants and applies it to the
sixth, repeating for all six. Its pooled score must improve over both the fixed
best basic candidate and a basic candidate selected separately within each fold.
Ties choose the baseline/first basic candidate and the lower combined weight.
Missing required basic candidates prevent final promotion.

## Artifact and export contract

Default evaluation still produces version-1 basic artifacts; default export
still writes exactly `narration_id`, `verb_output`, `noun_output`.
`--retain-action-logits` opts into artifact version 2. It stores CPU FP32 logits,
the exact ordered checkpoint action vocabulary and its hash, input hashes/paths,
an event-order hash, and independent reload verification. Fallback logits are
explicitly `None`. Basic artifacts are never reinterpreted as rich ones.
Dimensions, finite values, vocabulary identity, event order/coverage and exact
DistributedSampler padding duplicates are checked. Conflicting duplicates fail.
Both passes must agree on every retained value and on the ordered vocabulary.

Optional advanced export is available **after** real validation promotion and
later selected test inference with the same retention flag. Do not run that test
inference now. The advanced exporter requires `--action-weight 0.25` (or `0.50`)
and `--validation-evidence /actual/promoted/comparison.json` in addition to the
existing `scripts/export_sta2.py` arguments. It rejects provisional evidence,
identity/weight drift, missing robustness, changed evidence sources, or an
existing advanced destination. Use a new destination under `results/sta2/`.

It preserves both marginal vectors and every test-table row in original order,
adding exactly 100 distinct finite Python-float `action_output` scores keyed by
`<verb>,<noun>`. Validation and export use the same float64 scoring function,
descending score then numeric pair ID (`verb*300+noun`), top-100 dictionary and
first-five action hits. Serialization must preserve scores and rankings. The
strict validator stays basic by default; opt in explicitly:

```bash
/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python scripts/validate_sta_submission.py \
  /actual/results/submission_sta.pt --events data/raw/EPIC_100_test.csv --advanced
```

The adjacent `.provenance.json` records checkpoint/vocabulary/input hashes,
selected weight, validation evidence and its hash, and output SHA-256. The
existing combined ZIP validator accepts the advanced course field. This task
performs no ZIP upload or Codabench submission.

## Local checks

Use the existing CPU environment; no model download is needed:

```powershell
& C:/Users/Emiel/miniconda3/envs/rd_lab/python.exe -m unittest tests.test_evaluation tests.test_sta2.test_sta2_actions tests.test_sta2.test_sta2_evaluation tests.test_sta2.test_sta2_export -q
```

Synthetic checks cover actual two-pass evaluator retention, default behavior,
reload disagreement, vocabulary remapping/reordering, unseen pairs, verified
fallbacks, invalid vectors, event loss/duplicates/padding, deterministic ties,
top-100 export/reload ranking, selection gates and advanced export provenance.
Generated local logs and test outputs stay under ignored `results/`.

On 1 December, the focused suite passed **38 tests** and both new Bash files
passed `bash -n` in local WSL. A broader STA2 run (102 tests, 15 skipped) encountered
five failures in untouched training code: Git provenance subprocess errors and
division by zero when a tiny CPU validation pass measured zero elapsed time on
Windows. Those training/environment issues were left outside this change.
Logs: `results/sta2/action-improvement-focused.log` and
`results/sta2/action-improvement-tests.log`. Real VSC inference, timing, budget
and scoring results are still required.

Changed files:

| Files | Purpose |
| --- | --- |
| `src/sta2/evaluation.py`, `src/sta2/artifacts.py` | Opt-in logits, versioned identities, coverage, duplicate and reload checks |
| `src/sta2/action_scoring.py` | Shared ranking, score mixing, metrics and participant robustness |
| `scripts/evaluate_sta2.py`, `scripts/compare_sta2_actions.py` | Two-pass collection, CPU preflight/reuse and comparison |
| `scripts/export_sta2.py`, `scripts/validate_sta_submission.py` | Explicit advanced export/validation with selection evidence; basic defaults preserved |
| `scripts/prepare_sta2_actions.sh`, `slurm/sta2_actions_a100.slurm` | Quote-only preparation and validation-only inference launcher |
| `tests/test_sta2/test_sta2_actions.py`, `docs/sta2_action_scoring.md` | Synthetic tests and this handoff |
