"""Verify recorded compact inputs and publish complete validation predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sta2.artifacts import comparison_identity, load_prediction_artifact, verify_fallbacks
from src.sta2.data import load_events, sha256_file
from src.sta2.evaluation import (
    evaluation_action_pairs, frequency_priors, load_evaluation_checkpoint,
    score_prediction_records, verify_evaluation_inputs, write_json_atomic,
)
from src.sta2.transforms import resolve_preprocessing


EXPECTED_CHECKPOINT = "4d064a88e73f5ed20d0bd9f189575dec77376971124ba7f8634e94c95ad75c9c"
EXPECTED_EVENTS = 7450
EXPECTED_TRAIN_EVENTS = 59767
EXPECTED_FALLBACKS = 24
EXPECTED_SCORE = 0.07795323199984491
PARTICIPANTS = ["P08", "P20", "P21", "P28", "P29", "P37"]
PUBLISHED_NAME = "compact-epoch2-validation-4d064a88"
HANDOFF = "results/sta2/handoffs/compact-11988986-20261206T112610359192Z/best.pt"


def context(args):
    if sha256_file(args.checkpoint) != EXPECTED_CHECKPOINT:
        raise ValueError("checkpoint is not the selected compact epoch-2 snapshot")
    checkpoint = load_evaluation_checkpoint(args.checkpoint)
    config = checkpoint["configuration"]
    if checkpoint["epoch"] != 2 or config["head"]["depth"] != 2:
        raise ValueError("expected compact depth 2, checkpoint epoch 2")
    if config["experiment"]["observed_only"]:
        raise ValueError("expected observed plus predicted future features")
    paths = {name: getattr(args, name) for name in (
        "annotations", "train_split", "validation_split", "raw_dir", "metadata", "backbone_checkpoint",
    )}
    for name, path in paths.items():
        if path.resolve() != Path(config["paths"][name]).resolve():
            raise ValueError(f"input path differs from recorded compact inputs: {name}")
    backbone_config = yaml.safe_load(args.backbone_config.read_text())
    if backbone_config != config["backbone_config"]:
        raise ValueError("backbone configuration differs from training")
    if resolve_preprocessing(backbone_config.get("preprocessing")) != resolve_preprocessing():
        raise ValueError("evaluator preprocessing differs from the recorded preprocessing")
    if sha256_file(args.metadata) != config["metadata_sha256"]:
        raise ValueError("timeline manifest contents differ from training")
    train = load_events(args.annotations, split="train", train_split=args.train_split, validation_split=args.validation_split)
    events = load_events(args.annotations, split="validation", train_split=args.train_split, validation_split=args.validation_split)
    if len(train) != EXPECTED_TRAIN_EVENTS or len(events) != EXPECTED_EVENTS or sorted(events.participant_id.unique()) != PARTICIPANTS:
        raise ValueError("validation/training coverage or participant split changed")
    verified = verify_evaluation_inputs(
        checkpoint, backbone_checkpoint=args.backbone_checkpoint, annotations=args.annotations,
        train_split=args.train_split, validation_split=args.validation_split, train_events=train,
    )
    pairs = evaluation_action_pairs(pd.read_csv(args.annotations), num_verbs=97, num_nouns=300)
    identity = {
        **comparison_identity(args.annotations, args.train_split, args.validation_split, pairs),
        "checkpoint_sha256": EXPECTED_CHECKPOINT, "checkpoint_epoch": 2,
        "checkpoint_configuration": config, "observed_only": False,
        "backbone_sha256": verified["backbone_sha256"],
        "auxiliary_action_vocabulary_sha256": verified["auxiliary_action_vocabulary_sha256"],
        "inference_inputs": {
            "raw_dir": str(args.raw_dir.resolve()), "timing_manifest": str(args.metadata.resolve()),
            "timing_manifest_sha256": sha256_file(args.metadata),
            "backbone_config_sha256": sha256_file(args.backbone_config),
        },
    }
    inputs = {
        "paths": {name: str(path.resolve()) for name, path in paths.items()},
        "backbone_config": str(args.backbone_config.resolve()),
        "backbone_config_sha256": sha256_file(args.backbone_config),
        "timing_manifest_sha256": sha256_file(args.metadata),
        "split_hashes": verified["split_hashes"],
    }
    return events, pairs, checkpoint["action_vocabulary"], frequency_priors(train, num_verbs=97, num_nouns=300), identity, inputs


def verify_results(directory, ctx):
    events, pairs, vocabulary, priors, identity, _inputs = ctx
    predictions = directory / "predictions.pt"
    metrics_path = directory / "metrics.json"
    digest = sha256_file(predictions)
    metadata, rows = load_prediction_artifact(predictions, events, identity)
    verify_fallbacks(rows, priors)
    recomputed, _ = score_prediction_records(rows, action_pairs=pairs, auxiliary_action_vocabulary=tuple(map(tuple, vocabulary)))
    if recomputed["validation_events"] != EXPECTED_EVENTS or recomputed["prior_fallback_count"] != EXPECTED_FALLBACKS:
        raise ValueError("expected complete validation coverage and fallback count")
    if not math.isclose(recomputed["action_mt5r"], EXPECTED_SCORE, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Action MT5R differs from expected epoch-2 score: {recomputed['action_mt5r']}")
    metrics = json.loads(metrics_path.read_text())
    for key, value in metadata.items():
        if metrics.get(key) != value:
            raise ValueError(f"metrics.json disagrees with prediction provenance: {key}")
    for key, value in recomputed.items():
        supplied = metrics.get(key)
        if isinstance(value, float):
            if not isinstance(supplied, (int, float)) or not math.isclose(supplied, value, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"metrics.json disagrees with recomputed metric: {key}")
        elif supplied != value:
            raise ValueError(f"metrics.json disagrees with recomputed metric: {key}")
    if sha256_file(predictions) != digest:
        raise ValueError("prediction artifact changed during verification")
    return {"prediction_sha256": digest, "metrics_sha256": sha256_file(metrics_path),
            "validation_events": recomputed["validation_events"], "prior_fallback_count": recomputed["prior_fallback_count"],
            "action_mt5r": recomputed["action_mt5r"], "fresh_reload_verified": True}


def grant_access(share_root, directory):
    gpfs_root = Path(os.environ["VSC_SCRATCH_GPFS1"]).resolve()
    share_root = share_root.resolve()
    if not share_root.is_relative_to(gpfs_root) or share_root == gpfs_root:
        raise ValueError("publication must use a dedicated directory within this user's GPFS scratch")
    subprocess.run(["setfacl", "-m", "u:vsc39706:--x", str(gpfs_root)], check=True)
    subprocess.run(["setfacl", "-m", "u:vsc39706:r-x", str(share_root), str(directory)], check=True)
    files = [str(p) for p in directory.iterdir() if p.is_file()]
    if files:
        subprocess.run(["setfacl", "-m", "u:vsc39706:r--", *files], check=True)


def publish(args, ctx):
    destination = args.share_root.resolve() / PUBLISHED_NAME
    if destination.exists():
        verified = verify_results(destination, ctx)
        grant_access(args.share_root, destination)
        return {**verified, "reused": True, "directory": str(destination)}
    source = args.source_dir.resolve()
    verified = verify_results(source, ctx)
    args.share_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{PUBLISHED_NAME}.preparing-", dir=args.share_root))
    try:
        shutil.copyfile(source / "predictions.pt", temporary / "predictions.pt")
        metrics = json.loads((source / "metrics.json").read_text())
        metrics.update(source_predictions_path=metrics.get("predictions_path"), source_metrics_path=metrics.get("metrics_path"),
                       predictions_path=str(destination / "predictions.pt"), metrics_path=str(destination / "metrics.json"))
        write_json_atomic(temporary / "metrics.json", metrics)
        if sha256_file(temporary / "predictions.pt") != verified["prediction_sha256"]:
            raise ValueError("publication copy differs from verified predictions")
        published_verified = verify_results(temporary, ctx)
        report = {**published_verified, "source_metrics_sha256": verified["metrics_sha256"],
                  "checkpoint_sha256": EXPECTED_CHECKPOINT, "source_directory": str(source),
                  "published_directory": str(destination), "recorded_inputs": ctx[-1],
                  "verified_utc": datetime.now(timezone.utc).isoformat(), "job_id": os.environ.get("SLURM_JOB_ID")}
        write_json_atomic(temporary / "verification.json", report)
        (temporary / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(temporary.iterdir()) if p.is_file()))
        grant_access(args.share_root, temporary)
        if destination.exists():
            raise FileExistsError(destination)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return {**published_verified, "reused": False, "directory": str(destination)}


def reuse_private_predictions(args, ctx, search_root):
    """Reuse a matching completed evaluator artifact before spending GPU credits."""
    for path in sorted(search_root.rglob("metrics.json")):
        try:
            metrics = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(metrics, dict):
            continue
        if (metrics.get("split") != "validation"
                or metrics.get("checkpoint_sha256") != EXPECTED_CHECKPOINT
                or not isinstance(metrics.get("inference_inputs"), dict)
                or not (path.parent / "predictions.pt").is_file()):
            continue
        # A matching-but-inconsistent completed result requires investigation,
        # not an automatic duplicate inference allocation.
        verify_results(path.parent, ctx)
        args.source_dir = path.parent
        return publish(args, ctx)
    return None


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", choices=("prepare", "publish"))
    result.add_argument("--checkpoint", type=Path, default=ROOT / HANDOFF)
    result.add_argument("--annotations", type=Path, default=ROOT / "data/raw/EPIC_100_train.csv")
    result.add_argument("--train-split", type=Path, default=ROOT / "data/processed/EPIC_100_train_participant_split.csv")
    result.add_argument("--validation-split", type=Path, default=ROOT / "data/processed/EPIC_100_validation_participant_split.csv")
    result.add_argument("--backbone-config", type=Path, default=ROOT / "configs/sta2/data_backbone.yaml")
    result.add_argument("--backbone-checkpoint", type=Path)
    result.add_argument("--raw-dir", type=Path)
    result.add_argument("--metadata", type=Path)
    result.add_argument("--share-root", type=Path)
    result.add_argument("--source-dir", type=Path)
    result.add_argument("--report", type=Path)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    gpfs = Path(os.environ["VSC_SCRATCH_GPFS1"])
    args.backbone_checkpoint = args.backbone_checkpoint or Path(os.environ["VSC_DATA"]) / "sta2/checkpoints/vjepa2_1_vitG_384.pt"
    args.raw_dir = args.raw_dir or gpfs / "epic_sta/raw_fixed"
    args.metadata = args.metadata or gpfs / "epic_sta/sta2_timelines_from_a100_62936500/manifest.json"
    args.share_root = args.share_root or gpfs / "sta2-share-vsc39706"
    ctx = context(args)
    destination = args.share_root.resolve() / PUBLISHED_NAME
    if args.mode == "prepare":
        subprocess.run([sys.executable, str(ROOT / "scripts/check_sta2_metadata.py"),
                        "--metadata-dir", str(args.metadata.parent), "--raw-dir", str(args.raw_dir),
                        "--annotations", str(args.annotations), "--video-info", str(ROOT / "data/raw/EPIC_100_video_info.csv")], check=True)
        result = {"recorded_inputs_verified": True, "recorded_inputs": ctx[-1], "reusable": destination.exists()}
        if destination.exists():
            result.update(verify_results(destination, ctx))
            grant_access(args.share_root, destination)
            result["directory"] = str(destination)
        else:
            args.share_root.mkdir(parents=True, exist_ok=True)
            # Confirm sharing permissions work before allocating a GPU.
            grant_access(args.share_root, args.share_root)
            reused = reuse_private_predictions(args, ctx, ROOT / "results/sta2")
            if reused:
                result.update(reused, reusable=True)
        print("PASS: selected epoch-2 checkpoint and recorded validation inputs", flush=True)
    else:
        if args.source_dir is None:
            raise ValueError("--source-dir is required for publication")
        result = publish(args, ctx)
        print("PASS: verified and published compact epoch-2 validation predictions", flush=True)
    if args.report:
        write_json_atomic(args.report, result)
    if result.get("directory"):
        print("predictions.pt:", Path(result["directory"]) / "predictions.pt", flush=True)
        print("metrics.json:", Path(result["directory"]) / "metrics.json", flush=True)
    return result


if __name__ == "__main__":
    main()
