# Possible STA improvements after the first Codabench submission

Recorded on 1 December 2026 for R&D Group 2. Niels is working on the new head; the exact scope and status of his current changes should be checked before overlapping work.

## Verified baseline

- Model: V-JEPA 2.1 ViT-G, 384px, with the original four-block STA head.
- Selected development checkpoint: epoch 5 from training job `62771307`.
- Internal validation: **8.774957568731417% Action MT5R**, over 7,450 events.
- Codabench hidden test: **11.664517434816867% Action MT5R**, over 9,668 events.
- Codabench tail Action MT5R: **7.886312399584154%**.
- Test inference job `62995861` completed with exit `0:0`, two inference passes agreed, 28 prior fallbacks, and zero video errors.
- Submitted scoring method: `P(verb=v) * P(noun=n)`, using the basic verb/noun payload.
- Saved results: `results/sta2/codabench-first-62771307/vjepa2_1_original_head_codabench_sta_results.json` and the adjacent detailed report directory. These generated artifacts are Git-ignored and may exist only in the local checkout.

Internal validation and Codabench use different event sets. Select architectures, scoring weights, and ensembles on the fixed internal validation split; record hidden-test scores separately. No expected improvement is guaranteed.

## Improvement options

| Priority | Improvement | Work and resource requirements | Selection rule |
| --- | --- | --- | --- |
| 1: independent of the new head | Evaluate the existing trained action classifier and combine its joint scores with verb/noun pair scores | Extend artifact collection, comparison, and optional advanced export. Requires GPU inference to collect currently discarded action logits; no retraining. Scoring sweeps can then run on CPU. | Compare on all 7,450 validation events. Promote a combined scorer only if it improves on the best basic candidate by at least 0.5 percentage points and passes the participant robustness check below. |
| 2: when Niels's checkpoint is ready | Ensemble the original model and the new head model | Obtain matching validation prediction artifacts for both models, then average the verb and noun probability vectors 50/50 on CPU. Test inference for a model still requires GPU time if no matching artifact exists. | Compare both individual models and the fixed blend on the same split. Use the blend only if it exceeds the stronger individual model by at least 0.5 percentage points. |
| 3: after selecting the recipe | Retrain the selected single-model recipe on all allowed training labels | Increase from 59,767 development-training events to all 67,217 supplied labelled events. The final-training workflow exists. This requires a substantial training allocation and subsequent test inference. | Freeze the recipe and selected epoch count first. Train a fresh head with the frozen backbone; preserve the schedule horizon. Use no final validation or hidden-test labels. Proceed only when the live quote, remaining budget, and queue/runtime forecast fit. |
| 4: optional additional training | Compare focal loss with the current cross-entropy training | A separate controlled training run, keeping architecture, split, inputs, and other settings fixed. First check whether Niels already includes this experiment. | Evaluate overall, tail, and unseen-pair validation metrics. Treat it as lower priority than evaluating existing models and scores. |

The recommended immediate work is improvement 1, followed by the old/new/ensemble comparison. The existing runbook targets 3 December for model selection and 9 December for submission preparation. Recheck feasibility and budget before starting further allocations.

Focal loss is enabled in the [JFAA reference training configuration](https://github.com/CorrineQiu/JFAA/blob/main/configs/jfaa_vjepa2_vitG_train.yaml). Its sampling protocol is not permission to change the course's action-start-minus-one-second observation boundary.

## Implementation brief for improvement 1

### Objective and boundaries

Implement an opt-in workflow to evaluate the already trained action classifier in the original checkpoint. This is separate from changing or training Niels's new head. Preserve the existing basic inference/export behavior by default and keep the submitted baseline immutable.

Read `docs/sta2_codabench_runbook.md`, especially section 5, and `docs/sta2_first_submission_62771307.md`. Inspect the current implementation before editing:

- `src/sta2/head.py` and `src/sta2/model.py`: the action classifier exists and receives auxiliary cross-entropy supervision.
- `src/sta2/evaluation.py`: inference checks `action_logits` but stores only verb/noun probabilities in prediction records.
- `src/sta2/artifacts.py` and `scripts/evaluate_sta2.py`: identities, distributed merging, saved artifacts, and independent reload verification.
- `scripts/export_sta2.py`, `scripts/validate_sta_submission.py`, and `scripts/validate_codabench_bundle.py`: basic export and course-format validation. The strict STA validator currently expects exactly the three basic keys.
- `tests/`: existing evaluation, artifact, export, and scoring tests.

### Data and checkpoint identities

- Local checkout: `C:\Users\Emiel\Documents\RnD\R-D_Group2`, branch `STA2_dev`.
- VSC checkout: `/data/leuven/397/vsc39706/R-D_Group2`.
- Python on VSC: `/data/leuven/397/vsc39706/conda_envs/rd_sta2/bin/python`.
- Checkpoint: `results/sta2/full-h100-62771307/checkpoints/best.pt`.
- Checkpoint SHA-256: `9890d287eb4e9a7b6da61c470adcff955859b5e1d372e71821ca026e11a12610`.
- Frozen backbone: `/data/leuven/397/vsc39706/sta2/checkpoints/vjepa2_1_vitG_384.pt`.
- Backbone configuration: `configs/sta2/data_backbone.yaml`.
- Supplied labels: `data/raw/EPIC_100_train.csv`.
- Fixed development splits: `data/processed/EPIC_100_train_participant_split.csv` and `data/processed/EPIC_100_validation_participant_split.csv`.
- Development timing manifest: `/scratch/leuven/397/vsc39706/epic_sta/sta2_timelines_local/manifest.json`.
- Raw videos: `/scratch/leuven/397/vsc39706/epic_sta/raw_fixed`.
- Internal validation has 7,450 events, including 488 events from 251 action pairs absent from development training. Retain all of them.
- Existing test predictions: `results/sta2/competition-final-62995861/selected/verified/predictions.pt`. They do not retain action logits and cannot supply the proposed direct-head scores without new inference or a verified matching richer artifact.

### Required behavior

1. Add an explicit opt-in flag and versioned artifact metadata for action-score retention. Save CPU FP32 action logits for usable-context events and the exact ordered checkpoint action vocabulary. Validate dimensions, finiteness, vocabulary identity, event order/coverage, checkpoint/backbone/data identities, and duplicate handling under distributed inference. Do not silently reinterpret existing basic artifacts.
2. Extend independent reload verification to cover the retained action outputs. Define an explicit fallback representation: unavailable-context events must use verified training-only priors for final scores, never arbitrary action-head outputs or future video.
3. Implement a reusable CPU comparison for the same complete validation set:
   - Baseline: rank allowed verb/noun pairs by `P(verb) * P(noun)`.
   - Dedicated action classifier alone as a diagnostic, with explicit handling and reporting of pairs absent from its vocabulary.
   - Combined scoring with direct-head weights 0.25 and 0.50. Normalize factored scores over the shared allowed pair list, map the softmax action-head scores into that list using actual pair IDs, and combine the two distributions. Keep a factored component so training-unseen pairs remain scoreable. For fallback events, use the training-prior factored scores independently of the direct-head weight.
4. Report Action/Verb/Noun MT5R, seen/unseen training-action-pair performance, per-participant results, fallback counts, and full coverage. Use deterministic descending-score ranking with numeric pair-ID tie breaks. Apply the same top-100 export and top-five scoring logic during validation.
5. To promote a combined scorer, require at least 0.5 percentage points of overall Action MT5R improvement over the best basic candidate. Check robustness by selecting a weight on five held-out validation participants and applying it to the sixth, pooling those held-out predictions across all six participants. If the required basic comparator is not available yet, report a provisional result instead of claiming final promotion.
6. If advanced export is implemented, make it opt-in. Preserve `verb_output` and `noun_output` and add `action_output` containing exactly 100 distinct finite scores keyed as `<verb_class>,<noun_class>`. Preserve every event and test-table order. Keep the existing basic validator strict; add explicit advanced validation or an explicit opt-in mode. Record checkpoint/vocabulary/input hashes, selected weight, validation evidence, and output hashes.
7. Test actual failure modes: vocabulary reordering, training-unseen pairs, fallback behavior, non-finite/wrong-shaped vectors, missing/duplicate events, distributed padding, reload disagreement, deterministic ties, exactly 100 valid pairs, serialization/ranking agreement, and unchanged default basic behavior. Use small synthetic fixtures for CPU tests; do not require a large backbone download for unit tests.

### Execution and deliverables

- First complete local implementation and meaningful CPU checks. Put reusable code in `scripts/` and `src/sta2/`, launchers in `slurm/`, and instructions in `docs/`.
- Put generated predictions, reports, and archives under a new `results/sta2/` experiment directory and keep them Git-ignored. Do not overwrite the baseline checkpoint, predictions, submission, or recorded scores.
- Inspect for reusable matching artifacts before requesting new inference. GPU validation inference is needed if no verified artifact retaining action logits exists. Collect the required outputs once per independent reload pass, then run scoring-weight comparisons on CPU.
- Use short, self-contained VSC Bash commands with the confirmed Python path. The current workflow has no direct VSC execution from this PC: Emiel runs remote commands and pastes their output. Do not claim remote jobs or evaluations ran locally.
- Commit and push only task-related changes to `STA2_dev` for Emiel to pull. Do not overwrite independent work by Niels.
- Before any GPU allocation, obtain a live quote and check remaining budget. Do not submit duplicate jobs, restart training, launch hidden-test inference before validation selection, or upload to Codabench.
- Deliver changed files, local checks and limitations, exact VSC pull/quote/run commands, expected output paths, and an evidence-based decision after real validation results arrive. Do not invent a score gain.

## Copyable prompt for a new Codex chat

```text
Implement improvement 1 from docs/sta2_possible_improvements.md: evaluate the existing trained action classifier in our original V-JEPA 2.1 four-block STA model and optionally combine it with verb/noun pair scores.

Read that file in full, including its implementation brief, then read the referenced runbook and inspect the implementation. Niels is working on the new head; preserve his work and do not start a competing architecture or training run.

Our original model achieved 11.664517434816867% Action MT5R on Codabench. Its internal validation result is 8.774957568731417% on 7,450 events. These are separate datasets. Select scoring changes only on the fixed internal validation split.

Complete the local opt-in artifact, reload-verification, CPU comparison, export/validation support, and meaningful synthetic tests described in the brief. Preserve existing basic behavior and all submitted artifacts. Compare the factored baseline, the dedicated classifier as a diagnostic, and combined direct-head weights 0.25 and 0.50. Retain training-unseen pairs and training-only prior fallbacks.

Commit and push task-related changes to STA2_dev, then give short exact VSC commands for me to pull, quote, and run validation inference. Direct VSC access is not available from this local workflow; I execute remote commands and paste results. GPU inference needs a live quote and remaining-budget check before allocation. Do not retrain, submit duplicate jobs, run test inference before selecting the scorer, or upload to Codabench. Keep generated reports under ignored results/ and report actual evidence without inventing score improvements.
```
