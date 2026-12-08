"""Compare existing AR checkpoints on validation and replay the winner on test."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from make_submission import softmax, validate


N_VERB, N_NOUN = 97, 300
N_ACTION = 100
RANK_DEPTH = 5
RUN_ORDER = ("exp_aug_strong", "exp_attn", "ar_videomae_full")
METHODS = ("mean_joint", "reciprocal_rank")
METRIC_KEYS = [f"{task}_top{k}" for task in ("verb", "noun", "action") for k in (1, 5)]


def read_events(path, labelled):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    ids = [row["narration_id"] for row in rows]
    if not ids or any(not nid or not nid.strip() for nid in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: expected nonempty, unique narration IDs")
    if not labelled:
        return ids, None, None
    labels = np.array([(int(row["verb_class"]), int(row["noun_class"])) for row in rows])
    if ((labels < 0) | (labels >= (N_VERB, N_NOUN))).any():
        raise ValueError(f"{path}: validation labels are out of range")
    participants = np.array([row.get("participant_id") or nid.split("_", 1)[0]
                             for row, nid in zip(rows, ids)])
    return ids, labels, participants


def load_predictions(path, ids, labels=None, *, eval_crops=None):
    with np.load(path, allow_pickle=False) as data:
        if eval_crops is not None:
            crops = data["eval_crops"] if "eval_crops" in data else np.array(1)
            if crops.ndim != 0 or crops.dtype.kind not in "iu" or crops.item() != eval_crops:
                raise ValueError(f"{path}: expected predictions from {eval_crops} crop(s)")
        source_ids = data["narration_id"]
        if source_ids.ndim != 1 or source_ids.dtype.kind != "U":
            raise ValueError(f"{path}: narration_id must be a one-dimensional string array")
        positions = {nid: index for index, nid in enumerate(source_ids)}
        if len(positions) != len(source_ids):
            raise ValueError(f"{path}: duplicate narration IDs")
        missing, extra = set(ids) - positions.keys(), positions.keys() - set(ids)
        if missing or extra:
            raise ValueError(f"{path}: missing {len(missing)} IDs, unexpected {len(extra)} IDs")
        order = [positions[nid] for nid in ids]
        probabilities = []
        for key, width in (("verb", N_VERB), ("noun", N_NOUN)):
            logits = data[key]
            if (logits.shape != (len(ids), width) or logits.dtype.kind != "f"
                    or not np.isfinite(logits).all()):
                raise ValueError(f"{path}: expected finite {key} logits with shape ({len(ids)}, {width})")
            label_key = f"{key}_true"
            if labels is not None or label_key in data:
                targets = data[label_key]
                expected = labels[:, len(probabilities)] if labels is not None else -1
                if targets.shape != (len(ids),) or not np.all(targets[order] == expected):
                    raise ValueError(f"{path}: {key} labels disagree with the event table or split")
            probabilities.append(softmax(logits[order].astype(np.float64)))
    return tuple(probabilities)


def top_indices(scores, count):
    """Sort by descending score, breaking exact ties by numeric class ID."""
    split = len(scores) - count
    boundary = np.partition(scores, split)[split]
    higher = np.flatnonzero(scores > boundary)
    tied = np.flatnonzero(scores == boundary)[:count - len(higher)]
    indices = np.concatenate((higher, tied))
    return indices[np.lexsort((indices, -scores[indices]))]


def ranked_actions(joints, average, method):
    top = top_indices(average, N_ACTION)
    if method == "mean_joint":
        return top, average[top]

    votes = {}
    for joint in joints:
        for rank, action in enumerate(top_indices(joint, RANK_DEPTH), 1):
            # 60/rank gives exact integer votes for ranks 1–5. Stable sorting
            # resolves ties in favor of the earlier checkpoint, then its rank.
            votes[action] = votes.get(action, 0) + 60 // rank
    fused = sorted(votes, key=votes.get, reverse=True)
    ordered = np.array((fused + [action for action in top if action not in votes])[:N_ACTION])
    return ordered, 1.0 / np.arange(1, N_ACTION + 1)


def predictions_for(models, method, weights=None):
    for index in range(len(models[0][0])):
        verbs = [verb[index] for verb, _ in models]
        nouns = [noun[index] for _, noun in models]
        joints = [(verb[:, None] * noun[None, :]).ravel() for verb, noun in zip(verbs, nouns)]
        mean_joint = np.average(joints, axis=0, weights=weights)
        action, scores = ranked_actions(joints, mean_joint, method)
        yield (np.average(verbs, axis=0, weights=weights),
               np.average(nouns, axis=0, weights=weights), action, scores)


def hits_for(verb, noun, action, label):
    target_verb, target_noun = label
    truth = (target_verb, target_noun, target_verb * N_NOUN + target_noun)
    ranks = (top_indices(verb, 5), top_indices(noun, 5), action[:5])
    return [hit for top, target in zip(ranks, truth)
            for hit in (top[0] == target, target in top)]


def score(models, method, labels, weights=None):
    return np.array([hits_for(verb, noun, action, label)
                     for (verb, noun, action, _), label in zip(predictions_for(models, method, weights), labels)])


def summarize(hits, participants):
    overall = dict(zip(METRIC_KEYS, (hits.mean(axis=0) * 100).tolist()))
    groups = {}
    for participant in np.unique(participants):
        mask = participants == participant
        groups[participant] = {
            "events": int(mask.sum()),
            **dict(zip(METRIC_KEYS[::2], (hits[mask, ::2].mean(axis=0) * 100).tolist())),
        }
    return {"events": len(hits), **overall, "by_participant": groups}


def build_records(ids, models, method, weights=None):
    return [
        {
            "narration_id": nid,
            "verb_output": verb.tolist(),
            "noun_output": noun.tolist(),
            "action_output": {f"{int(pair) // N_NOUN},{int(pair) % N_NOUN}": float(score)
                              for pair, score in zip(action, scores)},
        }
        for nid, (verb, noun, action, scores) in zip(ids, predictions_for(models, method, weights))
    ]


def save_verified(path, rows, ids, labels=None, expected_hits=None):
    import torch

    validate(rows, ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        torch.save(rows, staged)
        reloaded = torch.load(staged, map_location="cpu", weights_only=True)
        validate(reloaded, ids)
        for before, after in zip(rows, reloaded):
            if before != after or list(before["action_output"]) != list(after["action_output"]):
                raise ValueError("Submission records or action ordering changed after reload")
        if labels is not None:
            hits = []
            for row, label in zip(reloaded, labels):
                scores = row["action_output"]
                ordered = sorted(scores, key=scores.get, reverse=True)
                actions = [int(v) * N_NOUN + int(n) for v, n in (k.split(",") for k in ordered)]
                hits.append(hits_for(np.array(row["verb_output"]), np.array(row["noun_output"]),
                                     np.array(actions), label))
            if not np.array_equal(hits, expected_hits):
                raise ValueError("Reloaded submission does not reproduce validation hits")
        staged.replace(path)


def compare(paths, events, out_dir):
    ids, labels, participants = read_events(events, labelled=True)
    names = [name for name in RUN_ORDER if name in paths]
    if len(names) < 2 or set(names) != paths.keys() or names[0] != RUN_ORDER[0]:
        raise ValueError("Compare requires exp_aug_strong and at least one other supported checkpoint")
    predictions = {name: load_predictions(paths[name], ids, labels, eval_crops=1) for name in names}
    candidates = [([name], "mean_joint") for name in names]
    candidates += [(names[:size], method) for size in range(2, len(names) + 1) for method in METHODS]
    results = []
    best = None
    best_hits = None
    for runs, method in candidates:
        models = [predictions[name] for name in runs]
        hits = score(models, method, labels)
        metrics = summarize(hits, participants)
        result = {"runs": runs, "method": method, **metrics}
        results.append(result)
        print(f"{'+'.join(runs):45} {method:16} {metrics['action_top1']:.4f}% Action Top-1",
              flush=True)
        if best is None or (result["action_top1"], -len(runs)) > (best["action_top1"], -len(best["runs"])):
            best, best_hits = result, hits

    recipe = {"runs": best["runs"], "method": best["method"]}
    rows = build_records(ids, [predictions[name] for name in recipe["runs"]], recipe["method"])
    save_verified(out_dir / "validation.pt", rows, ids, labels, best_hits)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {'+'.join(recipe['runs'])} ({recipe['method']}) at {best['action_top1']:.4f}%")


def compare_crops(center_path, three_crop_path, attention_path, events, out_dir):
    """Keep the selected checkpoint ensemble fixed and vary the strong model's crops."""
    ids, labels, participants = read_events(events, labelled=True)
    if len(set(participants)) < 2:
        raise ValueError("The crop comparison requires at least two validation participants")
    center = load_predictions(center_path, ids, labels, eval_crops=1)
    three_crop = load_predictions(three_crop_path, ids, labels, eval_crops=3)
    attention = load_predictions(attention_path, ids, labels, eval_crops=1)
    method = "mean_joint"
    baseline_hits = score([center, attention], method, labels)
    candidate_hits = score([three_crop, attention], method, labels)
    baseline = summarize(baseline_hits, participants)
    candidate = summarize(candidate_hits, participants)
    largest = max(baseline["by_participant"], key=lambda p: baseline["by_participant"][p]["events"])
    action_column = METRIC_KEYS.index("action_top1")
    action_delta = candidate_hits[:, action_column].astype(int) - baseline_hits[:, action_column].astype(int)
    gain = 100.0 * int(action_delta.sum()) / len(ids)
    gain_without_largest = 100.0 * float(action_delta[participants != largest].mean())
    minimum_gain = 0.3
    promoted = gain >= minimum_gain and gain_without_largest > 0
    counts = {"exp_aug_strong": 3 if promoted else 1, "exp_attn": 1}
    recipe = {"runs": list(counts), "method": method, "eval_crops": counts}
    comparison = {
        "single_center": summarize(score([center], method, labels), participants),
        "single_three_crop": summarize(score([three_crop], method, labels), participants),
        "ensemble_center": baseline,
        "ensemble_three_crop": candidate,
        "action_top1_gain_pp": gain,
        "excluded_participant": largest,
        "action_top1_gain_without_largest_pp": gain_without_largest,
        "minimum_gain_pp": minimum_gain,
        "promoted": promoted,
    }
    selected_models = [three_crop if promoted else center, attention]
    rows = build_records(ids, selected_models, method)
    save_verified(out_dir / "validation.pt", rows, ids, labels, candidate_hits if promoted else baseline_hits)
    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    (out_dir / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"Ensemble Action Top-1: {baseline['action_top1']:.4f}% center, "
          f"{candidate['action_top1']:.4f}% three crops ({gain:+.4f} pp)")
    print(f"Gain without {largest}: {gain_without_largest:+.4f} pp. "
          f"Selected {counts['exp_aug_strong']} crop(s) for exp_aug_strong.")


def compare_weights(paths, events, out_dir):
    """Compare fixed weights for the existing center-only ensemble."""
    runs = ("exp_aug_strong", "exp_attn")
    if paths.keys() != set(runs):
        raise ValueError("Compare-weights requires exactly exp_aug_strong and exp_attn")
    ids, labels, participants = read_events(events, labelled=True)
    groups = {name: participants == name for name in np.unique(participants)}
    if len(groups) < 2:
        raise ValueError("The weight comparison requires at least two validation participants")
    models = [load_predictions(paths[run], ids, labels, eval_crops=1) for run in runs]
    method = "mean_joint"
    baseline_hits = score(models, method, labels)
    baseline = summarize(baseline_hits, participants)
    candidates = []
    selected_weights = None
    selected_hits = baseline_hits
    best_gain = (0, 0)
    action_column = METRIC_KEYS.index("action_top1")
    print(f"50/50: {baseline['action_top1']:.4f}% Action Top-1")

    for weights in ((0.6, 0.4), (0.4, 0.6)):
        hits = score(models, method, labels, weights)
        metrics = summarize(hits, participants)
        action_delta = hits[:, action_column].astype(int) - baseline_hits[:, action_column].astype(int)
        net_by_participant = {name: int(action_delta[mask].sum()) for name, mask in groups.items()}
        most_improved = max(net_by_participant, key=net_by_participant.get)
        gain = 100.0 * int(action_delta.sum()) / len(ids)
        gain_without_most_improved = 100.0 * float(action_delta[~groups[most_improved]].mean())
        eligible = gain > 0 and gain_without_most_improved > 0
        candidates.append({
            "weights": dict(zip(runs, weights)),
            **metrics,
            "action_top1_gain_pp": gain,
            "action_top1_net_correct_by_participant": net_by_participant,
            "most_improved_participant": most_improved,
            "action_top1_gain_without_most_improved_pp": gain_without_most_improved,
            "eligible": eligible,
        })
        print(f"{weights[0]:.0%}/{weights[1]:.0%}: {metrics['action_top1']:.4f}% Action Top-1 "
              f"({gain:+.4f} pp, {gain_without_most_improved:+.4f} pp without {most_improved})")
        if eligible and (gain, gain_without_most_improved) > best_gain:
            best_gain = (gain, gain_without_most_improved)
            selected_weights, selected_hits = weights, hits

    recipe = {"runs": list(runs), "method": method, "eval_crops": dict.fromkeys(runs, 1),
              "weights": dict(zip(runs, selected_weights or (0.5, 0.5)))}
    report = {"baseline": {"weights": dict.fromkeys(runs, 0.5), **baseline},
              "candidates": candidates, "selected_weights": recipe["weights"],
              "promoted": selected_weights is not None}
    rows = build_records(ids, models, method, selected_weights)
    save_verified(out_dir / "validation.pt", rows, ids, labels, selected_hits)
    (out_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"Selected weights: {recipe['weights']}")


def export(paths, events, recipe_path, out):
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    runs, method = recipe["runs"], recipe["method"]
    if (method not in METHODS or not runs or runs != [name for name in RUN_ORDER if name in runs]
            or (len(runs) == 1 and method != "mean_joint")):
        raise ValueError(f"{recipe_path}: invalid ensemble recipe")
    if set(runs) != paths.keys():
        raise ValueError(f"Supply test logits for exactly these checkpoints: {', '.join(runs)}")
    crops = recipe.get("eval_crops", dict.fromkeys(runs, 1))
    if (not isinstance(crops, dict) or crops.keys() != paths.keys()
            or any(type(count) is not int or count not in (1, 3) for count in crops.values())):
        raise ValueError(f"{recipe_path}: invalid crop counts in ensemble recipe")
    weights = None
    if "weights" in recipe:
        named_weights = recipe["weights"]
        if (method != "mean_joint" or not isinstance(named_weights, dict) or named_weights.keys() != paths.keys()
                or any(type(weight) not in (float, int) or not 0 < weight <= 1 for weight in named_weights.values())
                or not np.isclose(sum(named_weights.values()), 1, rtol=0, atol=1e-12)):
            raise ValueError(f"{recipe_path}: mean_joint weights must be positive and sum to 1")
        if len(set(named_weights.values())) > 1:
            weights = [named_weights[name] for name in runs]
    ids, _, _ = read_events(events, labelled=False)
    models = [load_predictions(paths[name], ids, eval_crops=crops[name]) for name in runs]
    save_verified(out, build_records(ids, models, method, weights), ids)
    print(f"Verified {len(ids)} events in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    validation = subcommands.add_parser("compare", help="compare on the labelled participant split")
    weights = subcommands.add_parser("compare-weights", help="compare fixed weights for the center-only ensemble")
    for comparison in (validation, weights):
        comparison.add_argument("--out-dir", required=True, type=Path)
    crops = subcommands.add_parser("compare-crops", help="compare three crops against the center-only ensemble")
    crops.add_argument("--events", required=True, type=Path)
    crops.add_argument("--out-dir", required=True, type=Path)
    crops.add_argument("--center", required=True, type=Path, help="center-only exp_aug_strong NPZ")
    crops.add_argument("--three-crop", required=True, type=Path, help="three-crop exp_aug_strong NPZ")
    crops.add_argument("--attention", required=True, type=Path, help="center-only exp_attn NPZ")
    test = subcommands.add_parser("export", help="apply the frozen validation recipe to test logits")
    test.add_argument("--recipe", required=True, type=Path)
    test.add_argument("--out", required=True, type=Path)
    for subcommand in (validation, weights, test):
        subcommand.add_argument("--events", required=True, type=Path)
        subcommand.add_argument("--run", required=True, action="append", metavar="NAME=NPZ")
    args = parser.parse_args()
    paths = {}
    for entry in getattr(args, "run", ()):
        name, separator, path = entry.partition("=")
        if not separator or name not in RUN_ORDER or not path or name in paths:
            parser.error(f"Invalid or duplicate --run {entry!r}; use NAME=NPZ with {', '.join(RUN_ORDER)}")
        paths[name] = Path(path)
    try:
        if args.command == "compare":
            compare(paths, args.events, args.out_dir)
        elif args.command == "compare-crops":
            compare_crops(args.center, args.three_crop, args.attention, args.events, args.out_dir)
        elif args.command == "compare-weights":
            compare_weights(paths, args.events, args.out_dir)
        else:
            export(paths, args.events, args.recipe, args.out)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
