"""Turn the ensemble validation output into the files make_report.py expects.

Run from ar_baseline_videomae/ (needs torch, so use the rd_lab env):

    python scripts/ensemble_report_files.py \
        --val_pt "$VSC_SCRATCH/ar-ensemble/validation/validation.pt" \
        --comparison "$VSC_SCRATCH/ar-ensemble/validation/comparison.json" \
        --events ../data/processed/EPIC_100_validation_participant_split.csv \
        --out results/exp_ensemble

Writes results/exp_ensemble/preds_val.csv and metrics_eval.json (same format as the other runs).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--val_pt", required=True, type=Path)
ap.add_argument("--comparison", required=True, type=Path)
ap.add_argument("--events", required=True, type=Path)
ap.add_argument("--out", default=Path("results/exp_ensemble"), type=Path)
a = ap.parse_args()

import torch
rows = torch.load(a.val_pt, map_location="cpu", weights_only=True)
ev = pd.read_csv(a.events, encoding="utf-8-sig").set_index("narration_id")

recs = []
for r in rows:
    nid = r["narration_id"]
    scores = r["action_output"]                      # ordered by descending score
    recs.append({"narration_id": nid,
                 "verb_pred": int(np.argmax(r["verb_output"])),
                 "noun_pred": int(np.argmax(r["noun_output"])),
                 "action_pred": next(iter(scores)),   # "verb,noun" of the top-1 action
                 "verb_true": int(ev.loc[nid, "verb_class"]),
                 "noun_true": int(ev.loc[nid, "noun_class"])})
P = pd.DataFrame(recs)
a.out.mkdir(parents=True, exist_ok=True)
P.to_csv(a.out / "preds_val.csv", index=False)

best = next(x for x in json.load(open(a.comparison))
            if x["runs"] == ["exp_aug_strong", "exp_attn"] and x["method"] == "mean_joint")
m = {k: best[k] for k in ("verb_top1", "verb_top5", "noun_top1", "noun_top5", "action_top1", "action_top5")}
m["n"] = best["events"]
json.dump(m, open(a.out / "metrics_eval.json", "w"), indent=2)

ok = (P["action_pred"] == P["verb_true"].astype(str) + "," + P["noun_true"].astype(str)).mean() * 100
print(f"{len(P)} events; Action Top-1 from predictions {ok:.2f}% vs comparison.json {m['action_top1']:.2f}%")
assert abs(ok - m["action_top1"]) < 0.05, "predictions and comparison.json disagree"
