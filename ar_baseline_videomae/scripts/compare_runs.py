"""Put all experiment runs side by side in one table.

Run from ar_baseline_videomae/ (needs only pandas + numpy):
    python scripts/compare_runs.py --train_csv ../data/processed/EPIC_100_train_participant_split.csv

Looks in results/<run>/ for:
    metrics_eval.json   (official numbers from eval_ar.sbatch; falls back to best_metrics.json)
    config.json         (to show what changed w.r.t. the baseline)
    preds_val.csv       (optional: accuracy on frequent / middle / rare classes)
Writes results/summary.csv and results/summary.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TRACKED = {"frames": 16, "freeze_backbone": False, "aug": "basic", "lr": 5e-5, "head_lr": 1e-3,
           "wd": 0.05, "dropout": 0.1, "label_smoothing": 0.1, "loss": "ce", "la_tau": 1.0,
           "cb_beta": 0.999, "head": "linear", "attn_heads": 8, "mixup": 0.0, "mix_prob": 0.5, "epochs": 10, "seed": 1, "model": None}
BUCKETS = (("freq", 100, 10 ** 9), ("mid", 10, 100), ("rare", 0, 10))  # train clips per class: [lo, hi)


def load_json(p):
    return json.load(open(p)) if p.exists() else None


def bucket_acc(preds, counts_v, counts_n):
    out = {}
    for name, col, counts, true in (("verb", "verb_pred", counts_v, "verb_true"),
                                    ("noun", "noun_pred", counts_n, "noun_true")):
        c = preds[true].map(counts).fillna(0).to_numpy()
        ok = (preds[col] == preds[true]).to_numpy()
        for b, lo, hi in BUCKETS:
            m = (c >= lo) & (c < hi)
            out[f"{name}_{b}"] = round(100 * ok[m].mean(), 1) if m.any() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--train_csv", help="needed for the frequent / middle / rare breakdown")
    ap.add_argument("--baseline", default="videomae_b_f16_seed1")
    a = ap.parse_args()
    res = Path(a.results)

    counts_v = counts_n = None
    if a.train_csv:
        tr = pd.read_csv(a.train_csv)
        counts_v, counts_n = tr["verb_class"].value_counts(), tr["noun_class"].value_counts()

    base_cfg = load_json(res / a.baseline / "config.json") or {}
    rows = []
    for d in sorted(p for p in res.iterdir() if p.is_dir()):
        m = load_json(d / "metrics_eval.json")
        src = "eval"
        if m is None:
            m, src = load_json(d / "best_metrics.json"), "train"
        if m is None:
            continue
        cfg = load_json(d / "config.json") or {}
        diff = [f"{k}={cfg.get(k, dflt)}" for k, dflt in TRACKED.items()
                if cfg.get(k, dflt) != base_cfg.get(k, dflt)]
        row = {"run": d.name, "changes": "; ".join(diff) if d.name != a.baseline else "(baseline)",
               "verb_top1": m["verb_top1"], "noun_top1": m["noun_top1"], "action_top1": m["action_top1"],
               "verb_top5": m["verb_top5"], "noun_top5": m["noun_top5"], "action_top5": m["action_top5"],
               "from": src}
        if counts_v is not None and (d / "preds_val.csv").exists():
            row.update(bucket_acc(pd.read_csv(d / "preds_val.csv"), counts_v, counts_n))
        rows.append(row)

    if not rows:
        raise SystemExit(f"no runs with metrics found under {res}/")
    df = pd.DataFrame(rows)
    base = df[df.run == a.baseline]
    if len(base):
        df.insert(df.columns.get_loc("action_top1") + 1, "d_action",
                  (df.action_top1 - float(base.action_top1.iloc[0])).round(2))
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2)
    df.to_csv(res / "summary.csv", index=False)
    try:
        md = df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        md = df.to_string(index=False)
    (res / "summary.md").write_text(md + "\n")
    print(df.to_string(index=False))
    print(f"\nwritten: {res / 'summary.csv'}  {res / 'summary.md'}")


if __name__ == "__main__":
    main()
