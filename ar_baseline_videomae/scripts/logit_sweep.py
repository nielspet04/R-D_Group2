"""Post-hoc logit-adjustment sweep (no GPU needed).

A model trained with logit adjustment (tau=1) is fully 'balanced'. At test time we can
interpolate:  logits_t = logits + t * log(prior),  t=0 -> as trained (balanced),
t=1 -> adds the prior back (~ plain CE behaviour). Shows the trade-off between overall
accuracy and middle/rare-class accuracy.

Run from ar_baseline_videomae/:
  python scripts/logit_sweep.py --npz $VSC_SCRATCH/runs/exp_longtail_la/val_logits.npz \
      --train_csv ../data/processed/EPIC_100_train_participant_split.csv --out results/exp_longtail_la/sweep.csv
Note: choosing t on the validation set is slightly optimistic (report it as such).
"""
import argparse
import numpy as np
import pandas as pd

BUCKETS = (("freq", 100, 10 ** 9), ("mid", 10, 100), ("rare", 0, 10))


def prior(counts, n, min_count=10):
    c = np.bincount(counts[counts >= 0], minlength=n).astype(np.float64)
    c = np.clip(c, min_count, None)
    return np.log(c / c.sum()).astype(np.float32)


def topk_hit(logits, true, k):
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return (top == true[:, None]).any(1)


def joint_hits(vl, nl, vt, nt, k=5):
    lv = vl - np.logaddexp.reduce(vl, axis=1, keepdims=True)
    ln = nl - np.logaddexp.reduce(nl, axis=1, keepdims=True)
    j = (lv[:, :, None] + ln[:, None, :]).reshape(len(vl), -1)
    t = vt * nl.shape[1] + nt
    top = np.argpartition(-j, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(j, top, 1), 1), 1)
    return top[:, 0] == t, (top == t[:, None]).any(1)


def evaluate(vl, nl, vt, nt, cv, cn):
    out = {}
    v1, n1 = vl.argmax(1) == vt, nl.argmax(1) == nt
    a1, a5 = joint_hits(vl, nl, vt, nt)
    out.update(verb_top1=v1.mean() * 100, verb_top5=topk_hit(vl, vt, 5).mean() * 100,
               noun_top1=n1.mean() * 100, noun_top5=topk_hit(nl, nt, 5).mean() * 100,
               action_top1=a1.mean() * 100, action_top5=a5.mean() * 100)
    for name, ok, true, counts in (("verb", v1, vt, cv), ("noun", n1, nt, cn)):
        c = counts[true]
        for b, lo, hi in BUCKETS:
            m = (c >= lo) & (c < hi)
            out[f"{name}_{b}"] = ok[m].mean() * 100 if m.any() else np.nan
        recalls = [ok[true == k].mean() for k in np.unique(true) if (true == k).sum() >= 5]
        out[f"{name}_mean_recall"] = np.mean(recalls) * 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--out", default="sweep.csv")
    ap.add_argument("--ts", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--min_count", type=int, default=10)
    a = ap.parse_args()
    z = np.load(a.npz)
    vl, nl, vt, nt = z["verb"], z["noun"], z["verb_true"], z["noun_true"]
    tr = pd.read_csv(a.train_csv)
    nv, nn = vl.shape[1], nl.shape[1]
    cv = np.bincount(tr["verb_class"], minlength=nv)
    cn = np.bincount(tr["noun_class"], minlength=nn)
    pv, pn = prior(tr["verb_class"].to_numpy(), nv, a.min_count), prior(tr["noun_class"].to_numpy(), nn, a.min_count)
    rows = [{"t": t, **evaluate(vl + t * pv, nl + t * pn, vt, nt, cv, cn)} for t in a.ts]
    df = pd.DataFrame(rows).round(2)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
