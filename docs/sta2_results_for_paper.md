# STA2: experimental results and final submission recipe

Updated: **7 December 2026**. All metric values below are percentages unless stated otherwise; improvements are **percentage points (pp)**. Internal validation, historical Codabench results, and the newly generated hidden-test predictions are reported separately.

**Current status:** validation selection is complete; the selected model has produced independently verified hidden-test predictions; the combined AR/STA submission ZIP has passed local validation. **No Codabench score for the new advanced STA submission has been supplied yet.**

## 1. Text suitable for the results section

We evaluated two STA2 prediction heads on a fixed participant-disjoint validation split containing 7,450 events. Using a common deterministic action-ranking implementation, the original four-block head achieved 8.77200% class-mean Action Top-5 recall (Action MT5R), while the compact two-block head achieved 7.85195%. A fixed ensemble obtained by averaging the two models' verb and noun probability vectors achieved 9.30897%. We additionally evaluated the original model's existing action classifier: combining its action probabilities with normalized verb–noun product scores at equal weights achieved the highest validation score, 9.65391%. This exceeded the strongest basic ensemble by 0.34494 percentage points and the original factored baseline by 0.88191 percentage points. The combined scorer also passed a six-participant held-out weight-selection check, with a pooled improvement of 0.34494 percentage points over the basic comparators. We therefore selected the original epoch-5 checkpoint with action-classifier weight 0.5 for final test inference. This scoring change required no additional training and uses one checkpoint at deployment. Hidden-test inference retained all 9,668 events, including 28 training-prior fallbacks, and predictions agreed across two inference passes with independent checkpoint reload. The new hidden-test benchmark score remains pending.

## 2. Dataset, observation protocol, and metric

| Partition | Events | Participants / role |
|---|---:|---|
| Development training | 59,767 | 26 participants; used to fit the heads and fallback priors |
| Internal validation | 7,450 | P08, P20, P21, P28, P29, P37 |
| Complete supplied labeled set | 67,217 | 32 participants; defines the supplied annotation table |
| Course hidden test | 9,668 | Unlabeled course event table; scored externally by Codabench |

The validation set includes **488 events from 251 action pairs absent from development training**. These events remain in the evaluation. The common allowed action-pair vocabulary is constructed from the supplied course annotation table, including pairs absent from the development-training subset; it contains **3,568 pairs**. This vocabulary construction is shared across candidates.

The frozen backbone is **V-JEPA 2.1 ViT-G with 384-pixel crops**. Both heads use observed features and predicted future latent features. The STA input boundary is **one second before action start**. The configured sampler takes 32 frames at approximately 8 fps over the preceding four seconds, with every sampled frame preceding the boundary. Future latent prediction uses only this legal observed input. Events without usable legal context receive verb and noun frequency priors fitted on the development-training split.

The primary metric is class-mean Action Top-5 recall:

$$
\operatorname{MT5R} = \frac{100}{|\mathcal C|}
\sum_{c\in\mathcal C}
\frac{\sum_i \mathbf 1[y_i=c]\,\mathbf 1[c\in\operatorname{Top5}(s_i)]}
{\sum_i \mathbf 1[y_i=c]},
$$

where $\mathcal C$ contains the action classes present in the evaluated subset. Classes receive equal weight. This differs from event-weighted Top-5 accuracy. Overall class-mean recall cannot generally be recovered by averaging participant-level recalls.

## 3. Checkpoints and compatibility

| Candidate | Head depth | Selected epoch | Training / selection evidence |
|---|---:|---:|---|
| Original reference | 4 blocks | 5 | Run `62771307`; history contains 10 completed epochs |
| Compact | 2 blocks | 2 | Handoff from run `11988986`; reported early stopping after epoch 4, patience 2 |

For both checkpoints, the comparison verified the selected checkpoint hash, full validation-event coverage, annotation and participant-split hashes, frozen backbone identity/configuration, action vocabulary, event labels and alignment, and independent prediction-reload verification. The final model blend also required matching per-event context status and identical training-prior fallbacks. All **7,450 validation events** were retained, including **24 fallbacks**.

The original and compact timing-manifest hashes differ and are preserved in the provenance appendix. The compatibility checks establish agreement on the shared split, event identities, labels, and fallback handling; they do not claim that those two timing-manifest files are byte-identical. The compact handoff records migration to its GPFS inputs.

The compact run's reported patience is taken from its completed-run handoff, rather than inferred from the current repository YAML defaults. Exact resolved configurations remain in the checkpoint and run manifests.

## 4. Final validation comparison

**Use this table for the main paper comparison.** Every row was evaluated with the same deterministic action-ranking implementation over the same 7,450 events. The final implementation uses float64 action scoring and breaks score ties by numeric pair ID, `verb_class * 300 + noun_class`. Validation matches the advanced export: retain the top 100 action pairs and evaluate hits among the first five.

| Candidate / scoring recipe | Action MT5R (%) |
|---|---:|
| Original four-block head, factored verb–noun scores | 8.77200214 |
| Compact two-block head, factored verb–noun scores | 7.85194882 |
| Fixed 50/50 original–compact marginal-probability ensemble | 9.30896548 |
| Original action classifier alone, diagnostic | 8.71081610 |
| Original model: 25% action-classifier / 75% factored scores | 9.34180878 |
| **Original model: 50% action-classifier / 50% factored scores** | **9.65390922** |

The selected scorer improves on:

- The strongest basic candidate, the original–compact ensemble: **+0.34494373 pp**.
- The original factored baseline: **+0.88190707 pp**.

The compact head did not outperform the original head in this comparison. Averaging the two models' marginals improved over either basic single model, but the original model's combined action scorer achieved the highest validation score. The action classifier alone was slightly below the original factored baseline; its benefit was observed when combined with the factored distribution.

### Selection and participant-held-out check

The project selection policy requires a combined recipe to exceed the strongest basic comparator by **at least 0.2 pp** (`0.002` on the 0–1 scale). This margin is a project decision rule, not a course requirement or a statistical significance threshold.

All three required basic comparators—original, compact, and their fixed blend—were included in the final check. The report records:

| Selection field | Result |
|---|---|
| Basic comparators complete | `true` |
| Strongest basic comparator | `basic_blend` |
| Selected action-classifier weight | `0.5` |
| Improvement, 0–1 scale | `0.0034494373190543937` |
| Required improvement, 0–1 scale | `0.002` |
| Pooled participant-held-out improvement | **0.34494373190543937 pp** |
| Final status | **`promoted`** |

For each of the six validation participants, the procedure selected between action weights 0.25 and 0.50 using the other five participants, then evaluated the selected weight on the held-out participant. It pooled those held-out predictions before calculating class-mean recall. The check compared against both the strongest full-set basic candidate and a basic candidate selected separately within each fold. It did **not** retrain six networks and does not establish a positive gain on every individual participant. Per-participant and training-seen/unseen-pair breakdowns are stored in the full final report; they were not included in the supplied terminal summary.

## 5. Exact scoring recipes

Let $\mathcal A$ be the common allowed action-pair set and let $p_v$ and $p_n$ be the original model's verb and noun probabilities. Its normalized factored action distribution is

$$
q(v,n) = \frac{p_v(v)p_n(n)}{\sum_{(i,j)\in\mathcal A}p_v(i)p_n(j)},
\qquad (v,n)\in\mathcal A.
$$

The existing action classifier produces logits over its ordered training action vocabulary. Softmax probabilities are mapped into $\mathcal A$ by the actual verb/noun pair identities, with zero direct-head probability assigned to pairs outside that training vocabulary. Denote the resulting distribution by $r(v,n)$. For usable events, the selected action scores are

$$
s(v,n) = 0.5\,q(v,n) + 0.5\,r(v,n).
$$

The factored component keeps training-unseen action pairs scoreable. For the direct-head-only diagnostic, a usable event whose ground-truth pair is absent from the head vocabulary counts as a miss, including in zero-score ties. Fallback events always use the verified training-prior factored scores, independently of action weight. The verb and noun output vectors are unchanged by this action-scoring combination.

The separate original–compact ensemble averages **marginal probabilities** first:

$$
\bar p_v = 0.5p_v^{\rm original}+0.5p_v^{\rm compact},\qquad
\bar p_n = 0.5p_n^{\rm original}+0.5p_n^{\rm compact}.
$$

It then ranks actions using $\bar p_v(v)\bar p_n(n)$ over the same allowed pairs. Its fallback vectors remain unchanged. No model parameters or headline metric percentages are averaged. The selected final action-scoring combination uses the original checkpoint alone.

## 6. Earlier metrics retained for the audit trail

The training/legacy evaluator and the final export-aligned scorer use different ranking implementations: the legacy metric implementation uses `numpy.argpartition` for Top-5 membership, while the final scorer uses deterministic descending float64 scores with numeric pair-ID tie-breaking. Keep the following earlier values separate from the final table above.

| Earlier training / legacy evaluation | Verb MT5R (%) | Noun MT5R (%) | Action MT5R (%) |
|---|---:|---:|---:|
| Original checkpoint, epoch 5 | 21.68547451 | 24.49295056 | 8.77495757 |
| Compact checkpoint, epoch 2 | 19.07699726 | 24.41350863 | 7.79532320 |
| Fixed 50/50 marginal ensemble | 20.10010125 | 25.69783801 | 9.30896548 |

The exact event-level cause of every difference between legacy and final scores has not been separately audited. The final same-scorer comparison is authoritative for the selected recipe; do not combine its Action MT5R with unlabeled legacy marginal metrics in one results table. The legacy ensemble's reported gain was **0.53400791 pp**, whereas the final action-scoring table uses its own consistent baseline.

## 7. Hidden-test results and their current status

### Historical baseline Codabench result

The following is an **earlier scored basic STA submission**, reported on 30 November 2026. Its source is the stored Codabench scoring-result artifact. It uses the original checkpoint with factored verb–noun scoring and is separate from the newly selected advanced submission.

| Codabench subset | Verb MT5R (%) | Noun MT5R (%) | Action MT5R (%) |
|---|---:|---:|---:|
| Overall | 26.54218599 | 30.67646338 | 11.66451743 |
| Unseen participants | 34.25140146 | 33.15868459 | 14.03324190 |
| Tail | 18.07653002 | 21.22148597 | 7.88631240 |

The course scorer defines these unseen-participant and tail subsets. They are distinct from the internal participant split and from training-unseen action pairs. Internal validation and hidden-test scores use different event sets, so their absolute values are not directly comparable.

### New advanced submission

| Item | Verified value |
|---|---|
| Recipe | Original epoch-5 checkpoint; action weight 0.5 |
| Internal validation Action MT5R | **9.65390922%** |
| New Codabench overall / unseen / tail scores | **Pending; not supplied** |
| Hidden-test inference job | `63124712` |
| Job state / exit code | `COMPLETED` / `0:0` |
| Elapsed job time | **01:46:24** |
| Resources requested | 1 H100, 16 CPUs, 128000 MiB host RAM |
| Allocation limit | 04:00:00 |
| Quote for that four-hour request | **149,760 credits** |
| Actual settled credit charge | Not supplied; the quote is not the measured charge |
| Test events / prior fallbacks / video errors | **9,668 / 28 / 0** |
| Independent reload verification | Both inference passes agreed |
| Allowed action pairs | 3,568 |
| Export | `action_output` with exactly 100 finite distinct pairs per event, plus 97 verb and 300 noun scores |

The elapsed job time includes setup, input checks, model loading, both inference passes, advanced export and validation; it is not pure forward-pass timing. Niels's compact validation job `11993212` was separately reported as completed in **00:52:43**, exit `0:0`, with 7,450 events, 24 fallbacks and matching inference passes. These are different jobs/workloads and should not be used as a controlled hardware-speed comparison.

The new submission reuses the previous AR payload **byte-for-byte** and replaces only the STA payload. Both files cover all 9,668 course event IDs and both include explicit action scores on every row. The original archive remains unchanged. This work does not establish a new AR benchmark score or an AR-training result. The combined ZIP contains exactly `submission.pt` and `submission_sta.pt` at its root and passed the course-format and ZIP-integrity checks.

## 8. Reproducibility and artifacts

Stable VSC repository root: `/data/leuven/397/vsc39706/R-D_Group2`. Paths beginning with `/vsc-hard-mounts/leuven-data/397/vsc39706/` in terminal output are resolved paths to the same data location.

| Artifact | Location |
|---|---|
| Original checkpoint | `/data/leuven/397/vsc39706/R-D_Group2/results/sta2/full-h100-62771307/checkpoints/best.pt` |
| Compact checkpoint | `/gpfs1/scratch/397/vsc39710/sta2-share-vsc39706/compact-11988986-20261206T112610359192Z/best.pt` |
| Original validation predictions | `/data/leuven/397/vsc39706/R-D_Group2/results/sta2/action-scores-62771307/inference-63090153/verified/predictions.pt` |
| Compact validation predictions | `/gpfs1/scratch/397/vsc39710/sta2-share-vsc39706/compact-epoch2-validation-4d064a88/predictions.pt` |
| Legacy three-way comparison | `/data/leuven/397/vsc39706/R-D_Group2/results/sta2/reference-compact-20261206/comparison-complete-02pp.json` |
| Final complete selection evidence | `/data/leuven/397/vsc39706/R-D_Group2/results/sta2/reference-compact-20261206/final-recipe-02pp.json` |
| Verified test predictions and metrics | `/data/leuven/397/vsc39706/R-D_Group2/results/sta2/selected-action-test-62771307/inference-63124712/verified/` |
| Advanced STA export | `/data/leuven/397/vsc39706/R-D_Group2/results/sta2/selected-action-test-62771307/inference-63124712/submission_sta.pt` |
| STA export provenance | Same directory, `submission_sta.pt.provenance.json` |
| Historical Codabench results | Repository-relative `results/sta2/codabench-first-62771307/vjepa2_1_original_head_codabench_sta_results.json` |
| Local combined submission | Repository-relative `results/sta2/codabench-selected-63124712/group2-ar-sta-selected-63124712.zip` |

Generated outputs are Git-ignored. This Markdown file preserves their verified numerical summaries and identities without committing checkpoints or prediction files.

### SHA-256 identities

| Input / output | SHA-256 |
|---|---|
| Original checkpoint | `9890d287eb4e9a7b6da61c470adcff955859b5e1d372e71821ca026e11a12610` |
| Compact checkpoint | `4d064a88e73f5ed20d0bd9f189575dec77376971124ba7f8634e94c95ad75c9c` |
| Frozen backbone | `7aae1a3c7a31d258af9c985388b5d2f20587469380f2e11b54d7876ac8cfe58a` |
| Supplied annotations | `a3a7ef2e397bd8af12bd0496b09d61b1f2c1f3f6e1726fa86af50a27f4855e87` |
| VSC training split | `6d38adae5d4562a829339890ac9096c6e27504ae9478ca8a6f7a9f9ee55e5815` |
| VSC validation split | `229fc8689399c30b5a439e4b7dfb0c6bfdc99e280a0a13d88adf62135b483161` |
| Shared training action vocabulary | `5753778fc3ee16a5cad4dcea87a180f6bbac858faf8f4f1f847b4eae4e6ac6a9` |
| Original timing manifest | `4be7c73316fe56ecdf31535f4384e6ffe70d2e3b3b4952bd8d8776524178782a` |
| Compact timing manifest | `cd5e3a241583972b0c2c4474e476c462d2b542d422fd036ee15269e9d0007bfb` |
| Course test CSV | `b88a87c285d8c004e36c55a2eea021324a9649823ef80c9463896ca7c0325412` |
| Final validation-selection JSON | `c56687c40d8c4834078d511aaa4f9cc778907c8f4f8e84f266adc38857b9bea4` |
| New advanced STA payload | `13916cf5f857163d896a9c147ad14b72e72427ff766b8dc8c5499a41fa4672ad` |
| Reused AR payload | `09c176cb509257d6a9919cdf6dc761d16e0b381945825115b62cb9da5731079d` |
| New combined ZIP | `5c630b45a4a2be9e8bb3559f9bc826999ae93953f1c718bb60754df75ff08c33` |

The checkpoint/data identities and validation scores come from the supplied VSC comparison reports and terminal output. The new STA hash was independently matched to the VSC `SHA256SUMS` manifest after download. The AR bytes, combined archive hash, event coverage and archive structure were checked locally against the previous submission and the exact course CSV. The historical benchmark metrics were read from the stored scoring-result JSON.

Relevant implementation: `a18e621` introduced complete recipe comparison and the 0.2-pp selection margin; `bf0cf1b` added selected-recipe Slurm inference/export. Source locations are [action scoring](../src/sta2/action_scoring.py), [complete comparison](../scripts/compare_sta2_actions.py), [export and evidence checks](../scripts/export_sta2.py), and [test-job instructions](sta2_selected_test.md).

## 9. Interpretation and items to complete before publication

- The validation evidence supports the selected scoring recipe on this fixed split; it does not yet demonstrate a hidden-test improvement over the historical 11.66452% baseline.
- No confidence intervals, repeated-seed training results, or statistical significance tests were supplied. Describe the observed gains as point estimates.
- The pooled participant-held-out result checks scoring-weight selection with frozen networks, rather than independent end-to-end retraining across folds.
- Preserve the distinction between training-unseen action pairs and Codabench's unseen-participant subset.
- Once Codabench finishes scoring the new ZIP, add its submission ID, scoring artifact and overall/unseen/tail metrics. Keep internal validation scores in their own table.
- Add the settled credit charge if reporting compute cost; do not substitute the allocation quote or a prorated estimate.
- Retrieve the final report's marginal, per-participant and seen/unseen-pair breakdowns if those are needed in the paper. Do not populate them by mixing the legacy marginal table with the final action-ranking table.
