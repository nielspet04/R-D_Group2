"""CPU action scoring shared by validation and opt-in advanced export.

Scores use float64 arithmetic; Python floats preserve that ranking in torch.save.
Numeric pair IDs are verb * 300 + noun, independent of vocabulary row order.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math

import numpy as np


WEIGHTS = (0.25, 0.50)
MIN_ACTION_IMPROVEMENT = 0.002  # 0.2 percentage points on the [0,1] scale.
FALLBACK_REPRESENTATION = "null_logits_use_verified_training_factored_prior"


def meets_action_improvement(value):
    """Include the exact margin despite floating-point subtraction roundoff."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value >= MIN_ACTION_IMPROVEMENT or
            math.isclose(value, MIN_ACTION_IMPROVEMENT, rel_tol=0, abs_tol=1e-12)))


def checked_pairs(pairs):
    values = np.asarray(pairs)
    if (values.ndim != 2 or values.shape[1] != 2 or not len(values)
            or values.dtype.kind not in "iu" or np.any(values < 0)
            or np.any(values[:, 0] >= 97) or np.any(values[:, 1] >= 300)):
        raise ValueError("action vocabulary requires integer pairs in the 97/300 class ranges")
    values = values.astype(np.int64)
    if len(set(map(tuple, values))) != len(values):
        raise ValueError("action vocabulary contains duplicate pairs")
    return values


def event_order_sha256(events):
    rows = [[int(row.row_index), str(row.narration_id)] for row in events.itertuples()]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def validate_action_records(records, classes=None):
    """All rows opt in together; fallback rows have no usable head output."""
    inferred = classes
    for row in records:
        if "action_logits" not in row:
            raise ValueError("retained action_logits missing from event")
        fallback = row.get("status") in {"no_context", "video_error"}
        if row.get("status") not in {"full", "partial", "no_context", "video_error"} or row.get("used_frequency_prior") is not fallback:
            raise ValueError("action record status and fallback flag disagree")
        vector = row["action_logits"]
        if fallback:
            if vector is not None:
                raise ValueError("fallback action_logits must be null; use verified training priors")
            continue
        if (not isinstance(vector, np.ndarray) or vector.dtype != np.float32
                or vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all()):
            raise ValueError("action_logits must be a finite CPU FP32 vector")
        if inferred is None:
            inferred = len(vector)
        if vector.shape != (inferred,):
            raise ValueError("action_logits dimension differs from action vocabulary")


def rank_scores(scores, pair_ids=None, count=100):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("ranking requires finite score vector")
    ids = np.arange(len(scores)) if pair_ids is None else np.asarray(pair_ids)
    if ids.shape != scores.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("ranking requires distinct numeric IDs")
    return np.lexsort((ids, -scores))[:count]


class ActionScorer:
    def __init__(self, pairs, action_vocabulary):
        self.pairs = checked_pairs(pairs)
        self.vocabulary = checked_pairs(action_vocabulary)
        self.pair_ids = self.pairs[:, 0] * 300 + self.pairs[:, 1]
        lookup = {tuple(pair): index for index, pair in enumerate(self.pairs)}
        try:
            self.mapping = np.array([lookup[tuple(pair)] for pair in self.vocabulary])
        except KeyError as error:
            raise ValueError("head action vocabulary is outside allowed pairs") from error
        self.head_pairs = set(map(tuple, self.vocabulary))
        if len(self.pairs) < 100:
            raise ValueError("top-100 course export requires at least 100 allowed pairs")

    def scores(self, row, weight):
        if weight not in (0.0, *WEIGHTS, 1.0):
            raise ValueError("direct weight must be 0, 0.25, 0.50, or diagnostic 1")
        verb = np.asarray(row["verb_probabilities"], dtype=np.float64)
        noun = np.asarray(row["noun_probabilities"], dtype=np.float64)
        for vector, size in ((verb, 97), (noun, 300)):
            if (vector.shape != (size,) or not np.isfinite(vector).all()
                    or np.any(vector < 0) or not np.isclose(vector.sum(), 1, atol=1e-5)):
                raise ValueError("invalid marginal probability vector")
        factored = verb[self.pairs[:, 0]] * noun[self.pairs[:, 1]]
        total = factored.sum()
        if not total > 0:
            raise ValueError("factored distribution has no mass on allowed pairs")
        factored /= total
        # Fallbacks always use the verified training marginal product, for all weights.
        if row["used_frequency_prior"] or weight == 0:
            return factored
        validate_action_records([row], len(self.vocabulary))
        logits = row["action_logits"].astype(np.float64)
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        direct = np.zeros(len(self.pairs), dtype=np.float64)
        direct[self.mapping] = probabilities
        return (1 - weight) * factored + weight * direct

    def action_output(self, row, weight):
        scores = self.scores(row, weight)
        order = rank_scores(scores, self.pair_ids, 100)
        return {f"{self.pairs[i, 0]},{self.pairs[i, 1]}": float(scores[i]) for i in order}


def ranked_output_pairs(output):
    """Recover exactly the ranking used by validation, including ties."""
    pairs = checked_pairs([tuple(map(int, key.split(","))) for key in output])
    values = np.array(list(output.values()), dtype=np.float64)
    return pairs[rank_scores(values, pairs[:, 0] * 300 + pairs[:, 1], 100)]


def prediction_hits(records, scorer, weight):
    hits = []
    for row in records:
        # Construct the exact export dictionary, then score its first five pairs.
        pairs = ranked_output_pairs(scorer.action_output(row, weight))[:5]
        label = (row["verb_label"], row["noun_label"])
        action_hit = any(tuple(pair) == label for pair in pairs)
        if weight == 1 and not row["used_frequency_prior"] and label not in scorer.head_pairs:
            action_hit = False  # absent head pairs are unscoreable, never zero-score tie hits
        hits.append((
            int(row["verb_label"]) in rank_scores(row["verb_probabilities"], count=5),
            int(row["noun_label"]) in rank_scores(row["noun_probabilities"], count=5),
            action_hit,
        ))
    return np.asarray(hits, dtype=bool)


def mean_class_recall(labels, hits):
    return float(np.mean([hits[labels == value].mean() for value in np.unique(labels)]))


def summarize_hits(events, records, hits, train_pairs):
    labels = events[["verb_class", "noun_class"]].to_numpy(dtype=np.int64)
    action_labels = labels[:, 0] * 300 + labels[:, 1]
    seen = np.array([tuple(pair) in train_pairs for pair in labels])

    def subset(mask):
        count = int(mask.sum())
        result = {"events": count, "action_classes": len(np.unique(action_labels[mask])),
                  "prior_fallback_count": sum(records[i]["used_frequency_prior"] for i in np.flatnonzero(mask))}
        for column, name, target in ((0, "verb", labels[:, 0]), (1, "noun", labels[:, 1]), (2, "action", action_labels)):
            result[name + "_mt5r"] = mean_class_recall(target[mask], hits[mask, column]) if count else None
        return result

    return {
        "overall": subset(np.ones(len(events), dtype=bool)),
        "seen_training_pairs": subset(seen), "unseen_training_pairs": subset(~seen),
        "per_participant": {str(p): subset(events.participant_id.to_numpy() == p)
                            for p in sorted(events.participant_id.unique())},
        "event_counts_by_status": dict(Counter(row["status"] for row in records)),
    }


def compare_scorers(events, records, pairs, vocabulary, *, basic_candidates=None, basic_comparators_complete=False):
    """Full-set comparison and six-fold participant-held-out weight selection."""
    if len(events) != len(records) or not len(events):
        raise ValueError("comparison requires complete validation events")
    from src.sta2.evaluation import merge_prediction_records
    records = merge_prediction_records(records, events, world_size=1)
    validate_action_records(records, len(vocabulary))
    scorer = ActionScorer(pairs, vocabulary)
    train_pairs = scorer.head_pairs
    weights = {"factored": 0.0, "direct_diagnostic": 1.0, "combined_0.25": 0.25, "combined_0.50": 0.50}
    hits = {name: prediction_hits(records, scorer, weight) for name, weight in weights.items()}
    reports = {name: summarize_hits(events, records, value, train_pairs) for name, value in hits.items()}
    basics = {"factored": hits["factored"]}
    for name, candidate in (basic_candidates or {}).items():
        if name in hits:
            raise ValueError("basic candidate name conflicts with scorer")
        candidate = merge_prediction_records(candidate, events, world_size=1)
        if any((left["status"], left["used_frequency_prior"]) != (right["status"], right["used_frequency_prior"])
               for left, right in zip(records, candidate)):
            raise ValueError("basic candidate context availability differs")
        basics[name] = prediction_hits(candidate, scorer, 0.0)
        reports[name] = summarize_hits(events, candidate, basics[name], train_pairs)

    labels = events.verb_class.to_numpy(dtype=np.int64) * 300 + events.noun_class.to_numpy(dtype=np.int64)
    all_rows = np.ones(len(events), dtype=bool)

    def metric(value, mask):
        return mean_class_recall(labels[mask], value[mask, 2])

    def best(names, source, mask):
        # Input order breaks score ties: baseline first; combined 0.25 first.
        return max(names, key=lambda name: metric(source[name], mask))

    combined_names = ("combined_0.25", "combined_0.50")
    selected = best(combined_names, hits, all_rows)
    best_basic = best(basics, basics, all_rows)
    improvement = metric(hits[selected], all_rows) - metric(basics[best_basic], all_rows)
    participant_ids = events.participant_id.to_numpy()
    participants = sorted(set(participant_ids))
    heldout_hits = np.zeros_like(hits["factored"])
    heldout_basic = np.zeros_like(heldout_hits)
    folds = []
    if len(participants) != 6:
        raise ValueError("robustness selection requires exactly six validation participants")
    for participant in participants:
        heldout = participant_ids == participant
        selection = ~heldout
        chosen = best(combined_names, hits, selection)
        comparator = best(basics, basics, selection)
        heldout_hits[heldout] = hits[chosen][heldout]
        heldout_basic[heldout] = basics[comparator][heldout]
        folds.append({"held_out_participant": str(participant), "selection_events": int(selection.sum()),
                      "held_out_events": int(heldout.sum()), "selected_weight": weights[chosen],
                      "basic_comparator": comparator, "action_mt5r": metric(hits[chosen], heldout),
                      "basic_action_mt5r": metric(basics[comparator], heldout)})
    pooled_score = metric(heldout_hits, all_rows)
    fixed_basic_score = metric(basics[best_basic], all_rows)
    adaptive_basic_score = metric(heldout_basic, all_rows)
    # Require improvement over both the strongest full-set basic recipe and
    # the comparator chosen without each held-out participant's labels.
    robust_gain = pooled_score - max(fixed_basic_score, adaptive_basic_score)
    return {
        "schema_version": 1, "metric_scale": "[0,1]", "full_coverage": True,
        "events": len(events), "participants": participants,
        "ranking": "descending float64 score, then verb*300+noun; top100 export, first5 hits",
        "marginals": "Verb/Noun MT5R uses unchanged marginal outputs",
        "fallback": FALLBACK_REPRESENTATION,
        "head_vocabulary_missing_pairs": len(set(map(tuple, checked_pairs(pairs))) - train_pairs),
        "direct_unsupported_usable_events": sum(not row["used_frequency_prior"] and
            (row["verb_label"], row["noun_label"]) not in train_pairs for row in records),
        "direct_missing_pairs": "usable events absent from head vocabulary count as misses; fallback uses priors",
        "systems": reports,
        "selection": {
            "selected_weight": weights[selected], "best_basic": best_basic,
            "improvement": improvement, "required_improvement": MIN_ACTION_IMPROVEMENT,
            "basic_comparators_complete": bool(basic_comparators_complete),
            "status": ("promoted" if basic_comparators_complete and meets_action_improvement(improvement) and robust_gain > 0
                       else "not_promoted" if basic_comparators_complete else "provisional"),
        },
        "participant_robustness": {"folds": folds, "pooled_action_mt5r": pooled_score,
            "pooled_basic_action_mt5r": max(fixed_basic_score, adaptive_basic_score),
            "fixed_best_basic_action_mt5r": fixed_basic_score,
            "fold_selected_basic_action_mt5r": adaptive_basic_score, "improvement": robust_gain,
            "passes": robust_gain > 0,
            "pooled": summarize_hits(events, records, heldout_hits, train_pairs)},
    }
