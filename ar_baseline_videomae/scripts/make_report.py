import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

"""Report figures + tables from results/<run>/ (run from ar_baseline_videomae/):

    pip install pandas numpy matplotlib      # tabulate is optional (nicer markdown table)
    python scripts/make_report.py

Needs for every run in RUNS below: metrics_eval.json, metrics.jsonl, preds_val.csv
(and results/exp_longtail_la/sweep.csv for figure 2).
Optional: results/exp_ensemble/{preds_val.csv,metrics_eval.json} (made by scripts/ensemble_report_files.py)
add the ensemble to the tables and to figures 3 and 4.
Writes PNG + PDF figures, tables.tex / tables.md / CSVs to results/report_figs/.
"""
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--train_csv", default="../data/processed/EPIC_100_train_participant_split.csv")
ap.add_argument("--out", default="results/report_figs")
_a = ap.parse_args()
R, TRAIN, OUT = Path(_a.results), Path(_a.train_csv), Path(_a.out)
OUT.mkdir(parents=True, exist_ok=True)

RUNS = [("ar_videomae_full", "Baseline", "#666666"),
        ("exp_attn", "Attention pooling", "#257de0"),
        ("exp_aug_strong", "Strong aug + mixup", "#f47230"),
        ("exp_longtail_la", "Long-tail loss (tau=1)", "#6a4ce2")]
if (R / "exp_ensemble" / "preds_val.csv").exists() and (R / "exp_ensemble" / "metrics_eval.json").exists():
    RUNS.append(("exp_ensemble", "Ensemble (aug. + attn.)", "#00a37a"))  # keep it LAST: figures index RUNS[0..3]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False})

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

tr = pd.read_csv(TRAIN)
cv, cn = tr["verb_class"].value_counts(), tr["noun_class"].value_counts()
preds = {r: pd.read_csv(R / r / "preds_val.csv") for r, _, _ in RUNS}
met = {r: json.load(open(R / r / "metrics_eval.json")) for r, _, _ in RUNS}

def per_class_recall(p, col_pred, col_true, min_val=5):
    g = p.assign(ok=p[col_pred] == p[col_true]).groupby(col_true)["ok"].agg(["mean", "size"])
    return g[g["size"] >= min_val]["mean"] * 100, g

# ---------- tables ----------
rows = []
for r, name, _ in RUNS:
    m, p = met[r], preds[r]
    a_ok = (p["action_pred"] == p["verb_true"].astype(str) + "," + p["noun_true"].astype(str)).mean() * 100
    assert abs(a_ok - m["action_top1"]) < 0.05, (r, a_ok, m["action_top1"])  # preds file agrees with metrics
    vr, _ = per_class_recall(p, "verb_pred", "verb_true"); nr, _ = per_class_recall(p, "noun_pred", "noun_true")
    row = {"Run": name, "Verb@1": m["verb_top1"], "Noun@1": m["noun_top1"], "Action@1": m["action_top1"],
           "Verb@5": m["verb_top5"], "Noun@5": m["noun_top5"], "Action@5": m["action_top5"],
           "Verb mean-class recall": vr.mean(), "Noun mean-class recall": nr.mean()}
    for kind, col, true, counts in (("Verb", "verb_pred", "verb_true", cv), ("Noun", "noun_pred", "noun_true", cn)):
        c = p[true].map(counts).fillna(0).to_numpy(); ok = (p[col] == p[true]).to_numpy()
        for b, lo, hi in (("freq", 100, 1e9), ("mid", 10, 100), ("rare", 0, 10)):
            mk = (c >= lo) & (c < hi); row[f"{kind} {b}"] = ok[mk].mean() * 100 if mk.any() else np.nan
    rows.append(row)
T = pd.DataFrame(rows)

base = T.loc[0, "Action@1"]; T.insert(4, "dAction@1", T["Action@1"] - base)
T.round(2).to_csv(OUT / "table_all_runs.csv", index=False)

def tex(df, cols, fmt, caption, label):
    head = " & ".join(c.replace("@", "@") for c in cols)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule", head + r" \\", r"\midrule"]
    best = {c: df[c].max() for c in cols[1:]}
    for _, x in df.iterrows():
        cells = [str(x[cols[0]])]
        for c in cols[1:]:
            if pd.isna(x[c]):
                cells.append("--")
                continue
            s = fmt.get(c, "{:.1f}").format(x[c])
            cells.append(rf"\textbf{{{s}}}" if abs(x[c] - best[c]) < 1e-9 and c not in ("dAction@1",) else s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

# Table 1 matches the paper (Verb@5 / Noun@5 left out).
c1 = ["Run", "Verb@1", "Noun@1", "Action@1", "dAction@1", "Action@5"]
c2 = ["Run", "Verb freq", "Verb mid", "Verb rare", "Noun freq", "Noun mid", "Noun rare", "Verb mean-class recall", "Noun mean-class recall"]
(OUT / "tables.tex").write_text(
    tex(T, c1, {"dAction@1": "{:+.2f}"}, "Action recognition on our validation split (7,450 clips, unseen participants). Top-1 / Top-5 accuracy (\\%).", "tab:main") + "\n\n" +
    tex(T, c2, {}, "Accuracy (\\%) by training-set frequency of the true class (frequent: $\\geq$100 training clips, middle: 10--99, rare: $<$10) and mean per-class recall (classes with $\\geq$5 validation clips).", "tab:buckets") + "\n")
def md_table(df, nd):
    try:
        return df.round(nd).to_markdown(index=False)
    except ImportError:  # tabulate not installed
        return df.round(nd).to_string(index=False)
(OUT / "tables.md").write_text("\n".join(["## Table 1: main results (validation, %)", md_table(T[c1], 2), "",
                                           "## Table 2: by class frequency + mean-class recall", md_table(T[c2], 1)]) + "\n")

# ---------- Fig 1: validation curves ----------
# (a) all four trained runs + the ensemble as a dashed reference line (no per-epoch curve exists for an ensemble)
# (b) validation CE only for runs with the same loss (the long-tail loss is a different objective -> left out)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for r, name, col in RUNS[:4]:
    h = [json.loads(l) for l in open(R / r / "metrics.jsonl") if l.strip()]
    ep = [x["epoch"] for x in h]
    ax[0].plot(ep, [x["val"]["action_top1"] for x in h], color=col, lw=2, marker="o", ms=4, mec="white", mew=1, label=name)
    if r != "exp_longtail_la":
        ax[1].plot(ep, [x["val"]["loss"] for x in h], color=col, lw=2, marker="o", ms=4, mec="white", mew=1, label=name)
if "exp_ensemble" in met:
    ev = met["exp_ensemble"]["action_top1"]
    ax[0].axhline(ev, color="#00a37a", lw=1.8, ls="--", label="Ensemble (aug. + attn.)")
ax[0].set_ylabel("Action Top-1 (%)"); ax[1].set_ylabel("Validation loss (CE)")
for a, t in zip(ax, ("(a) Validation action accuracy", "(b) Validation loss")):
    a.set_xlabel("Epoch"); a.set_title(t, loc="left", fontsize=9, color=INK); a.set_xticks(range(1, 11))
ax[0].set_xlim(1, 10); ax[0].legend(loc="center right", fontsize=7, bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); save(fig, "fig1_training_curves")

# ---------- Fig 2: long-tail trade-off (post-hoc t sweep) ----------
sw = pd.read_csv(R / "exp_longtail_la" / "sweep.csv")
fig, ax = plt.subplots(figsize=(4.8, 3.1))
for col, lab, c in (("action_top1", "Action Top-1", "#257de0"), ("verb_mean_recall", "Verb mean-class recall", "#f47230"),
                    ("noun_mean_recall", "Noun mean-class recall", "#00b894")):
    ax.plot(sw["t"], sw[col], color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=lab)
    ax.annotate(f"{sw[col].iloc[-1]:.1f}", (1, sw[col].iloc[-1]), xytext=(6, 0), textcoords="offset points", fontsize=7.5, va="center", color=INK)
    ax.annotate(f"{sw[col].iloc[0]:.1f}", (0, sw[col].iloc[0]), xytext=(-6, 0), textcoords="offset points", fontsize=7.5, va="center", ha="right", color=INK)
ax.axhline(met["ar_videomae_full"]["action_top1"], color=MUTED, lw=1, ls="--")
ax.text(-0.1, met["ar_videomae_full"]["action_top1"] + 0.5, "baseline Top-1 28.4", ha="left", fontsize=7.5, color=MUTED)
ax.set_ylim(11, 30.8)
ax.set_xlim(-0.12, 1.12); ax.set_xlabel(r"post-hoc adjustment $t$  (0 = balanced, 1 = prior restored)"); ax.set_ylabel("%")
ax.legend(loc="lower center", fontsize=7.5, ncol=1, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(); save(fig, "fig2_longtail_tradeoff")

# ---------- Fig 3: accuracy by class frequency ----------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
bk = ["freq", "mid", "rare"]; n = len(RUNS); w = 0.8 / n
for a, kind in zip(ax, ("Verb", "Noun")):
    for i, (r, name, col) in enumerate(RUNS):
        vals = [T.loc[i, f"{kind} {b}"] for b in bk]
        xs = np.arange(3) + (i - (n - 1) / 2) * w
        a.bar(xs, vals, width=w - 0.02, color=col, label=name)
        for x, v in zip(xs, vals):
            a.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=6, color=INK)
    a.set_xticks(range(3)); a.set_xticklabels(["frequent\n(≥100)", "middle\n(10–99)", "rare\n(<10)"])
    a.set_title(f"{kind}", loc="left", fontsize=9, color=INK); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Top-1 accuracy (%)"); ax[0].legend(fontsize=7, loc="upper right")
fig.text(0.5, -0.04, "training clips per class", ha="center", fontsize=8, color=MUTED)
fig.tight_layout(); save(fig, "fig3_accuracy_by_frequency")

# ---------- Fig 4: per participant ----------
def per_part(p):
    pid = p["narration_id"].str.split("_").str[0]
    ok = p["action_pred"] == p["verb_true"].astype(str) + "," + p["noun_true"].astype(str)
    return ok.groupby(pid).mean() * 100, ok.groupby(pid).size()
SER = [("Baseline", "ar_videomae_full", "#666666"), ("Strong aug + mixup", "exp_aug_strong", "#f47230")]
if "exp_ensemble" in preds:
    SER.append(("Ensemble (aug. + attn.)", "exp_ensemble", "#00a37a"))
pp = {r: per_part(preds[r]) for _, r, _ in SER}
pb, sz = pp["ar_videomae_full"]
fig, ax = plt.subplots(figsize=(4.8, 2.8)); xs = np.arange(len(pb)); n = len(SER); w = 0.8 / n
for i, (lab, r, col) in enumerate(SER):
    vals = pp[r][0].reindex(pb.index).values
    pos = xs + (i - (n - 1) / 2) * w
    ax.bar(pos, vals, w - 0.03, color=col, label=lab)
    for x, v in zip(pos, vals): ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=6)
ax.set_xticks(xs); ax.set_xticklabels([f"{p}\n(n={sz[p]})" for p in pb.index]); ax.set_ylabel("Action Top-1 (%)")
ax.grid(axis="x", visible=False); ax.set_ylim(0, 48); ax.legend(fontsize=6.5, loc="upper left", ncol=n)
fig.tight_layout(); save(fig, "fig4_per_participant")
tab = {"participant": pb.index, "clips": sz.values}
for lab, r, _ in SER: tab[r] = pp[r][0].reindex(pb.index).values.round(1)
pd.DataFrame(tab).to_csv(OUT / "table_per_participant.csv", index=False)

# ---------- Fig 5: per-class recall vs training frequency ----------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for a, (kind, pc, tc, counts) in zip(ax, (("Verb", "verb_pred", "verb_true", cv), ("Noun", "noun_pred", "noun_true", cn))):
    for r, name, col in (RUNS[0], RUNS[3]):
        rec, _ = per_class_recall(preds[r], pc, tc)
        x = np.array([max(counts.get(k, 0), 0.7) for k in rec.index])
        a.scatter(x, rec.values, s=14, color=col, alpha=0.75, edgecolor="white", linewidth=0.4, label=name)
    a.set_xscale("log"); a.set_xlabel("training clips of the class (log)"); a.set_ylabel("per-class recall (%)")
    a.set_title(f"{kind} classes (≥5 validation clips)", loc="left", fontsize=9, color=INK)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.07), markerscale=1.3)
fig.tight_layout(); save(fig, "fig5_recall_vs_frequency")
print(T.round(2).to_string(index=False))
