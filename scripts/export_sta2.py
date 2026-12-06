"""Export a verified E4 hidden-test artifact to the exact course payload.

Run evaluate_sta2.py --split test first. No model or optimizer is constructed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_sta_submission import validate_file, validate_submission
from src.sta2.artifacts import PRIMARY_SCORE, load_prediction_artifact, verify_fallbacks
from src.sta2.action_scoring import ActionScorer, WEIGHTS, meets_action_improvement, ranked_output_pairs
from src.sta2.data import load_events, sha256_file
from src.sta2.evaluation import (
    action_vocabulary_sha256, evaluation_action_pairs, frequency_priors,
    load_evaluation_checkpoint, verify_evaluation_inputs, write_json_atomic,
)


def save_submission_atomic(path, payload, expected_ids, *, advanced=False):
    """Validate in memory and after reload before replacing the destination."""
    validate_submission(payload, expected_ids, advanced=advanced)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        torch.save(payload, temporary)
        validate_file(temporary, expected_ids, advanced=advanced)
        if advanced:
            reloaded = torch.load(temporary, weights_only=True)
            for left, right in zip(payload, reloaded):
                if (left["action_output"] != right["action_output"] or
                        not (ranked_output_pairs(left["action_output"]) == ranked_output_pairs(right["action_output"])).all()):
                    raise ValueError("advanced serialization changed scores or ranking")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_submission(args):
    weight = getattr(args, "action_weight", None)
    evidence_path = getattr(args, "validation_evidence", None)
    advanced = weight is not None
    if advanced != (evidence_path is not None):
        raise ValueError("advanced export requires both --action-weight and --validation-evidence")
    if advanced and weight not in WEIGHTS:
        raise ValueError("only selected combined weights 0.25 and 0.50 may be exported")
    if advanced:
        from scripts.compare_sta2_actions import require_results_path
        require_results_path(args.output)
        if args.output.exists():
            raise FileExistsError("advanced output already exists; preserve/reuse the verified artifact")
    inputs = [args.predictions, args.checkpoint, args.backbone_checkpoint,
              args.annotations, args.train_split, args.validation_split, args.events]
    if advanced:
        inputs.append(evidence_path)
    metadata_path = args.output.with_suffix(args.output.suffix + ".provenance.json")
    protected = {Path(path).resolve() for path in inputs}
    if any(path.resolve() in protected for path in (
        args.output, metadata_path, metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    )):
        raise ValueError("output paths must not overwrite source artifacts")
    before = {str(path): sha256_file(path) for path in inputs}
    checkpoint = load_evaluation_checkpoint(args.checkpoint)
    train = load_events(args.annotations, split="train", train_split=args.train_split,
                        validation_split=args.validation_split)
    events = load_events(args.events, split="test")
    verified = verify_evaluation_inputs(
        checkpoint, backbone_checkpoint=args.backbone_checkpoint,
        annotations=args.annotations, train_split=args.train_split,
        validation_split=args.validation_split, train_events=train,
    )
    pairs = evaluation_action_pairs(pd.read_csv(args.annotations), num_verbs=97, num_nouns=300)
    expected = {
        "split": "test", "target_events_sha256": sha256_file(args.events),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "backbone_sha256": verified["backbone_sha256"],
        "split_hashes": verified["split_hashes"],
        "checkpoint_configuration": checkpoint["configuration"],
        "observed_only": checkpoint["configuration"]["experiment"]["observed_only"],
        "auxiliary_action_vocabulary_sha256": verified["auxiliary_action_vocabulary_sha256"],
        "valid_action_classes": len(pairs),
        "valid_action_vocabulary_sha256": action_vocabulary_sha256(pairs),
        "primary_action_score": PRIMARY_SCORE,
    }
    head = checkpoint["configuration"]["head"]
    if (head["num_verbs"], head["num_nouns"]) != (97, 300):
        raise ValueError("course export requires 97 verbs and 300 nouns")
    metadata, records = load_prediction_artifact(args.predictions, events, expected,
        require_action_logits=advanced, action_vocabulary=checkpoint["action_vocabulary"])
    verify_fallbacks(records, frequency_priors(train, num_verbs=97, num_nouns=300))
    payload = [{
        "narration_id": record["narration_id"],
        "verb_output": torch.from_numpy(record["verb_probabilities"].copy()),
        "noun_output": torch.from_numpy(record["noun_probabilities"].copy()),
    } for record in records]
    evidence = None
    if advanced:
        evidence = validate_selection_evidence(evidence_path, expected, weight)
        scorer = ActionScorer(pairs, checkpoint["action_vocabulary"])
        for item, row in zip(payload, records):
            item["action_output"] = scorer.action_output(row, weight)
    if before != {str(path): sha256_file(path) for path in inputs}:
        raise ValueError("source artifacts changed during export; rerun with immutable inputs")
    save_submission_atomic(args.output, payload, events.narration_id.tolist(), advanced=advanced)
    provenance = {
        "schema_version": 1, "evaluation_metadata": metadata,
        "source_sha256": before, "submission_sha256": sha256_file(args.output),
        "events": len(payload), "observed_only": expected["observed_only"],
    }
    if advanced:
        provenance.update(schema_version=2, action_weight=weight,
                          action_vocabulary=checkpoint["action_vocabulary"],
                          validation_evidence_sha256=sha256_file(evidence_path), validation_evidence=evidence)
    write_json_atomic(metadata_path, provenance)
    return provenance


def validate_selection_evidence(path, expected, weight):
    report = json.loads(Path(path).read_text())
    selection = report.get("selection", {})
    robustness = report.get("participant_robustness", {})
    if (report.get("schema_version") != 1 or report.get("events") != 7450
            or report.get("full_coverage") is not True or report.get("metric_scale") != "[0,1]"
            or report.get("participants") != ["P08", "P20", "P21", "P28", "P29", "P37"]
            or selection.get("status") != "promoted" or selection.get("selected_weight") != weight
            or selection.get("basic_comparators_complete") is not True
            or not meets_action_improvement(selection.get("improvement", 0))
            or not robustness.get("improvement", 0) > 0 or robustness.get("passes") is not True):
        raise ValueError("advanced export requires complete, promoted validation evidence and participant robustness")
    validation = report.get("evaluation_metadata", {})
    for key in ("checkpoint_sha256", "backbone_sha256", "split_hashes", "checkpoint_configuration",
                "observed_only", "auxiliary_action_vocabulary_sha256", "valid_action_vocabulary_sha256"):
        if validation.get(key) != expected[key]:
            raise ValueError(f"validation evidence identity differs: {key}")
    if (validation.get("split") != "validation" or validation.get("fresh_reload_verified") is not True
            or validation.get("action_retention", {}).get("reload_verified") is not True):
        raise ValueError("selection evidence must use verified validation outputs")
    systems = report.get("systems", {})
    selected_name = f"combined_{weight:.2f}"
    selected_score = systems.get(selected_name, {}).get("overall", {}).get("action_mt5r")
    basic_score = systems.get(selection.get("best_basic"), {}).get("overall", {}).get("action_mt5r")
    scores = (selected_score, basic_score, robustness.get("pooled_action_mt5r"), robustness.get("pooled_basic_action_mt5r"))
    folds = robustness.get("folds", [])
    if (any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in scores)
            or not math.isclose(selected_score - basic_score, selection["improvement"], abs_tol=1e-12)
            or not math.isclose(scores[2] - scores[3], robustness["improvement"], abs_tol=1e-12)
            or len(folds) != 6 or sorted(fold.get("held_out_participant", "") for fold in folds) != report["participants"]
            or sum(fold.get("held_out_events", 0) for fold in folds) != 7450
            or any(fold.get("selected_weight") not in WEIGHTS or fold.get("held_out_events", 0) <= 0
                   or fold.get("held_out_events", 0) + fold.get("selection_events", 0) != 7450 for fold in folds)):
        raise ValueError("selection evidence metrics or held-out coverage are inconsistent")
    sources = report.get("source_sha256", {})
    if not sources or any(sha256_file(source) != digest for source, digest in sources.items()):
        raise ValueError("validation evidence source hashes no longer match")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "checkpoint", "backbone-checkpoint", "annotations",
                 "train-split", "validation-split", "events", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--action-weight", type=float, choices=WEIGHTS,
                        help="Opt in to advanced action_output using the selected combined weight")
    parser.add_argument("--validation-evidence", type=Path,
                        help="Complete promoted comparison.json from compare_sta2_actions.py")
    result = export_submission(parser.parse_args(argv))
    print(f"Exported and validated {result['events']} hidden-test events")
    return result


if __name__ == "__main__":
    main()
