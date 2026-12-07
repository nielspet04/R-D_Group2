"""Verify/reuse action artifacts and compare the frozen original STA2 scorer on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sta2.action_scoring import compare_scorers
from src.sta2.artifacts import blend_marginal_records, comparison_identity, load_prediction_artifact, verify_fallbacks
from src.sta2.data import STAClipDataset, load_events, sha256_file
from src.sta2.evaluation import (
    action_vocabulary_sha256, evaluation_action_pairs, frequency_priors,
    load_evaluation_checkpoint, verify_evaluation_inputs, write_json_atomic,
)
from src.sta2.transforms import resolve_preprocessing


EXPECTED_CHECKPOINT = "9890d287eb4e9a7b6da61c470adcff955859b5e1d372e71821ca026e11a12610"
EXPERIMENT = ROOT / "results/sta2/action-scores-62771307"
PARTICIPANTS = ["P08", "P20", "P21", "P28", "P29", "P37"]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", type=Path, default=ROOT / "results/sta2/full-h100-62771307/checkpoints/best.pt")
    result.add_argument("--backbone-checkpoint", type=Path,
                        default=Path("/data/leuven/397/vsc39706/sta2/checkpoints/vjepa2_1_vitG_384.pt"))
    result.add_argument("--backbone-config", type=Path, default=ROOT / "configs/sta2/data_backbone.yaml")
    result.add_argument("--annotations", type=Path, default=ROOT / "data/raw/EPIC_100_train.csv")
    result.add_argument("--train-split", type=Path, default=ROOT / "data/processed/EPIC_100_train_participant_split.csv")
    result.add_argument("--validation-split", type=Path, default=ROOT / "data/processed/EPIC_100_validation_participant_split.csv")
    result.add_argument("--metadata", type=Path,
                        default=Path("/scratch/leuven/397/vsc39706/epic_sta/sta2_timelines_local/manifest.json"))
    result.add_argument("--raw-dir", type=Path, default=Path("/scratch/leuven/397/vsc39706/epic_sta/raw_fixed"))
    result.add_argument("--discover", action="store_true", help="CPU preflight and matching-artifact search; no inference")
    result.add_argument("--predictions", type=Path)
    result.add_argument("--output", type=Path, default=EXPERIMENT / "comparison.json")
    result.add_argument("--basic-candidate", action="append", default=[], metavar="NAME=PATH",
                        help="Additional verified basic validation predictions, e.g. compact and fixed blend")
    result.add_argument("--blend-basic-candidate", metavar="NAME",
                        help="Add basic_blend: fixed 50/50 marginals of the reference and a named --basic-candidate")
    result.add_argument("--basic-comparators-complete", action="store_true",
                        help="Declare that all team-required basic candidates are supplied; otherwise provisional")
    return result


def require_results_path(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("generated action reports/exports must stay under ignored results/")
    return resolved


def validation_context(args):
    print("CPU: verifying frozen checkpoint, splits, backbone and timing inputs...", flush=True)
    if sha256_file(args.checkpoint) != EXPECTED_CHECKPOINT:
        raise ValueError("checkpoint differs from original epoch-5 selection")
    checkpoint = load_evaluation_checkpoint(args.checkpoint)
    if checkpoint["epoch"] != 5 or checkpoint["configuration"]["head"]["depth"] != 4:
        raise ValueError("expected original four-block epoch-5 checkpoint")
    configuration = checkpoint["configuration"]
    if yaml.safe_load(args.backbone_config.read_text()) != configuration.get("backbone_config"):
        raise ValueError("backbone YAML differs from checkpoint")
    if resolve_preprocessing(configuration["backbone_config"].get("preprocessing")) != resolve_preprocessing():
        raise ValueError("evaluation preprocessing differs from training")
    train = load_events(args.annotations, split="train", train_split=args.train_split, validation_split=args.validation_split)
    events = load_events(args.annotations, split="validation", train_split=args.train_split, validation_split=args.validation_split)
    if len(train) != 59767 or len(events) != 7450 or sorted(events.participant_id.unique()) != PARTICIPANTS:
        raise ValueError("expected fixed complete 59,767/7,450 participant split")
    verified = verify_evaluation_inputs(checkpoint, backbone_checkpoint=args.backbone_checkpoint,
        annotations=args.annotations, train_split=args.train_split, validation_split=args.validation_split, train_events=train)
    vocabulary = checkpoint["action_vocabulary"]
    train_pairs = set(map(tuple, vocabulary))
    unseen = [tuple(pair) for pair in events[["verb_class", "noun_class"]].to_numpy() if tuple(pair) not in train_pairs]
    if (len(unseen), len(set(unseen))) != (488, 251):
        raise ValueError("training-unseen validation pairs were changed/dropped")
    timing_hash = sha256_file(args.metadata)
    if timing_hash != configuration.get("metadata_sha256"):
        raise ValueError("development timing manifest differs from training")
    pairs = evaluation_action_pairs(pd.read_csv(args.annotations), num_verbs=97, num_nouns=300)
    identity = {**comparison_identity(args.annotations, args.train_split, args.validation_split, pairs),
        "checkpoint_sha256": EXPECTED_CHECKPOINT, "checkpoint_configuration": configuration,
        "backbone_sha256": verified["backbone_sha256"],
        "observed_only": configuration["experiment"]["observed_only"],
        "auxiliary_action_vocabulary_sha256": action_vocabulary_sha256(vocabulary),
        "inference_inputs": {"raw_dir": str(args.raw_dir.resolve()), "timing_manifest": str(args.metadata.resolve()),
            "timing_manifest_sha256": timing_hash, "backbone_config_sha256": sha256_file(args.backbone_config)}}
    priors = frequency_priors(train, num_verbs=97, num_nouns=300)
    return events, pairs, vocabulary, priors, identity


def discover(args, context):
    events, pairs, vocabulary, priors, identity = context
    # Validate raw media identity and every used timeline without decoding video.
    dataset = STAClipDataset(events, args.raw_dir, args.metadata, split="validation", training=False)
    for video_id in sorted(events.video_id.unique()):
        if dataset.metadata[video_id]["status"] == "ok" and video_id in dataset.videos:
            dataset._timeline(video_id)
    candidates = sorted((ROOT / "results/sta2").rglob("predictions.pt"))
    if args.predictions is not None and args.predictions not in candidates:
        candidates.append(args.predictions)
    checks, reusable = [], []
    for path in candidates:
        try:
            _, rows = load_prediction_artifact(path, events, identity, require_action_logits=True, action_vocabulary=vocabulary)
            verify_fallbacks(rows, priors)
            reusable.append(str(path.resolve()))
            checks.append({"path": str(path), "reusable": True, "sha256": sha256_file(path)})
            print(f"REUSE {path.resolve()}", flush=True)
        except Exception as error:  # corrupt/unreadable candidates cannot be reused
            checks.append({"path": str(path), "reusable": False, "reason": str(error)})
            print(f"NOT REUSABLE {path}: {error}", flush=True)
    output = require_results_path(EXPERIMENT / "preparation/preflight.json")
    report = {"schema_version": 1, "preflight_passed": True, "identity": identity,
              "validation_events": len(events), "unseen_events": 488, "unseen_pairs": 251,
              "reusable_predictions": reusable, "candidate_checks": checks}
    write_json_atomic(output, report)
    print(f"Saved {output}")
    if not reusable:
        print("NO MATCHING ACTION ARTIFACT: obtain live quote and check remaining campaign budget before inference")
    return report


def compare(args, context):
    events, pairs, vocabulary, priors, identity = context
    if args.predictions is None:
        raise ValueError("--predictions is required for CPU comparison")
    output = require_results_path(args.output)
    paths = [args.predictions, args.checkpoint, args.backbone_checkpoint, args.annotations,
             args.train_split, args.validation_split, args.metadata, args.backbone_config]
    candidates = {}
    for item in args.basic_candidate:
        name, separator, path = item.partition("=")
        if not separator or not name or name in candidates:
            raise ValueError("--basic-candidate requires a unique NAME=PATH")
        candidates[name] = Path(path)
        paths.append(Path(path))
    blend_name = getattr(args, "blend_basic_candidate", None)
    if blend_name is not None and (blend_name not in candidates or "basic_blend" in candidates):
        raise ValueError("--blend-basic-candidate needs a named candidate and reserves basic_blend")
    protected = {path.resolve() for path in paths}
    if any(path in protected for path in (output, output.with_suffix(output.suffix + ".tmp"))):
        raise ValueError("comparison must not overwrite inputs")
    before = {str(path): sha256_file(path) for path in paths}
    metadata, rows = load_prediction_artifact(args.predictions, events, identity,
                                             require_action_logits=True, action_vocabulary=vocabulary)
    verify_fallbacks(rows, priors)
    basics = {}
    basic_identity = comparison_identity(args.annotations, args.train_split, args.validation_split, pairs)
    basic_metadata = {}
    for name, path in candidates.items():
        basic_metadata[name], basics[name] = load_prediction_artifact(path, events, basic_identity)
        if basic_metadata[name]["backbone_sha256"] != metadata["backbone_sha256"]:
            raise ValueError("basic candidate backbone differs")
        verify_fallbacks(basics[name], priors)
    if blend_name is not None:
        basics["basic_blend"] = blend_marginal_records(rows, basics[blend_name], events, priors)
        basic_metadata["basic_blend"] = {
            "kind": "derived_marginal_blend", "weights": [0.5, 0.5],
            "source_predictions": [str(args.predictions.resolve()), str(candidates[blend_name].resolve())],
            "source_metadata": [metadata, basic_metadata[blend_name]],
            "fallback": "preserve identical verified training priors",
        }
    report = compare_scorers(events, rows, pairs, vocabulary, basic_candidates=basics,
                             basic_comparators_complete=args.basic_comparators_complete)
    report.update(evaluation_metadata=metadata, basic_metadata=basic_metadata, source_sha256=before)
    if before != {str(path): sha256_file(path) for path in paths}:
        raise ValueError("comparison inputs changed while scoring")
    write_json_atomic(output, report)
    for name, result in report["systems"].items():
        print(f"{name}: Action MT5R {100 * result['overall']['action_mt5r']:.8f}%")
    print("Selection:", json.dumps(report["selection"], sort_keys=True))
    print("Participant-held-out improvement (pp):", 100 * report["participant_robustness"]["improvement"])
    print(f"Saved {output}")
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    if args.discover:
        # A failed rerun must never leave a stale passing preflight behind.
        write_json_atomic(EXPERIMENT / "preparation/preflight.json", {"preflight_passed": False})
    context = validation_context(args)
    return discover(args, context) if args.discover else compare(args, context)


if __name__ == "__main__":
    main()
