"""Turn the logits of a (test) evaluation into the Codabench AR submission.

1. Predict the hidden test events (GPU job, see the README text I gave you):
     python -m src.ar.train --eval_only --export --ckpt <run>/best.pt --out_dir <run>_test \
        --val_csv <EPIC_100_test.csv> --video_root <videos>      (NO --skip_missing)
   -> <run>_test/val_logits.npz  (raw verb/noun logits + narration_id)
2. Build + validate the file (CPU, run from ar_baseline_videomae/):
     python scripts/make_submission.py --npz <run>_test/val_logits.npz --ids_csv <EPIC_100_test.csv> \
        --out submission/submission.pt --zip
   Output per event: verb_output (97 probs), noun_output (300 probs) and action_output
   (the 100 best (verb,noun) pairs with score p(verb)*p(noun)), so no ambiguity about how the
   scorer should combine verb and noun.
3. Sanity check on the VALIDATION set (must reproduce your Top-1 numbers):
     python scripts/make_submission.py --npz <run>/val_logits.npz --ids_csv <val csv> \
        --out /tmp/val_submission.pt --check_csv <val csv>
"""
import argparse
import math
import zipfile
from pathlib import Path

import numpy as np


def softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def build_submission(ids, verb_logits, noun_logits, n_action=100):
    pv, pn = softmax(verb_logits.astype(np.float64)), softmax(noun_logits.astype(np.float64))
    n_noun = pn.shape[1]
    out = []
    for i, nid in enumerate(ids):
        joint = (pv[i][:, None] * pn[i][None, :]).ravel()
        top = np.argpartition(-joint, n_action - 1)[:n_action]
        top = top[np.argsort(-joint[top])]
        out.append({
            "narration_id": str(nid),
            "verb_output": [float(x) for x in pv[i]],
            "noun_output": [float(x) for x in pn[i]],
            "action_output": {f"{int(k) // n_noun},{int(k) % n_noun}": float(joint[k]) for k in top},
        })
    return out


def validate(sub, expected_ids, n_verb=97, n_noun=300):
    ids = [d["narration_id"] for d in sub]
    assert len(ids) == len(set(ids)), "duplicate narration_ids"
    missing, extra = set(expected_ids) - set(ids), set(ids) - set(expected_ids)
    assert not missing, f"{len(missing)} events missing, e.g. {sorted(missing)[:3]}"
    assert not extra, f"{len(extra)} unexpected events, e.g. {sorted(extra)[:3]}"
    for d in sub:
        assert len(d["verb_output"]) == n_verb and len(d["noun_output"]) == n_noun, d["narration_id"]
        assert all(math.isfinite(x) for x in d["verb_output"]) and all(math.isfinite(x) for x in d["noun_output"])
        assert len(d["action_output"]) == 100, d["narration_id"]
        for k, s in d["action_output"].items():
            v, n = k.split(",")
            assert 0 <= int(v) < n_verb and 0 <= int(n) < n_noun and math.isfinite(s)
    return len(ids)


def check_against_labels(sub, csv_path):
    import pandas as pd

    lab = pd.read_csv(csv_path).set_index("narration_id")
    ok_v = ok_n = ok_a = ok_v5 = ok_n5 = ok_a5 = 0
    for d in sub:
        v, n = int(lab.loc[d["narration_id"], "verb_class"]), int(lab.loc[d["narration_id"], "noun_class"])
        pv, pn = np.asarray(d["verb_output"]), np.asarray(d["noun_output"])
        ok_v += pv.argmax() == v
        ok_n += pn.argmax() == n
        ok_v5 += v in np.argsort(-pv)[:5]
        ok_n5 += n in np.argsort(-pn)[:5]
        ranked = sorted(d["action_output"], key=d["action_output"].get, reverse=True)
        ok_a += ranked[0] == f"{v},{n}"
        ok_a5 += f"{v},{n}" in ranked[:5]
    N = len(sub)
    print(f"from the SUBMISSION FILE ({N} events): verb {100*ok_v/N:.2f}/{100*ok_v5/N:.2f}  "
          f"noun {100*ok_n/N:.2f}/{100*ok_n5/N:.2f}  action {100*ok_a/N:.2f}/{100*ok_a5/N:.2f}  (top-1/top-5)")


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="val_logits.npz written by train.py --eval_only --export")
    ap.add_argument("--ids_csv", required=True, help="csv with all events that must be in the file (test csv)")
    ap.add_argument("--out", default="submission/submission.pt")
    ap.add_argument("--zip", action="store_true", help="also write a zip with submission.pt at its root")
    ap.add_argument("--zip_name", default="submission.zip", help="file name of that zip, e.g. AR.zip")
    ap.add_argument("--sta", help="optional: teammate's submission_sta.pt to put in the same zip")
    ap.add_argument("--check_csv", help="labelled csv: recompute Top-1/Top-5 from the written file (validation only)")
    a = ap.parse_args()

    z = np.load(a.npz)
    ids = z["narration_id"]
    sub = build_submission(ids, z["verb"], z["noun"])
    expected = pd.read_csv(a.ids_csv)["narration_id"].astype(str).tolist()
    n = validate(sub, expected)
    print(f"ok: {n} events, verb_output 97, noun_output 300, action_output 100, all finite")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import torch  # only needed for saving
    torch.save(sub, out)
    back = torch.load(out, weights_only=False)  # re-read what the scorer will read
    assert len(back) == n and set(back[0]) == {"narration_id", "verb_output", "noun_output", "action_output"}
    print(f"written: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if a.check_csv:
        check_against_labels(back, a.check_csv)
    if a.zip:
        zp = out.parent / a.zip_name
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(out, "submission.pt")  # must be at the ZIP root
            if a.sta:
                zf.write(a.sta, "submission_sta.pt")
        print(f"written: {zp}  contents: {zipfile.ZipFile(zp).namelist()}")


if __name__ == "__main__":
    main()
