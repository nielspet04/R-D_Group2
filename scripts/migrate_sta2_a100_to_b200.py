"""Prepare a separate B200 continuation of a completed two-A100 run on CPU."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.sta2.checkpoint_migration import migrate_a100_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--expected-epoch", type=int, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sta2/compact_b200.yaml")
    args = parser.parse_args(argv)

    import torch
    import yaml
    from src.sta2.data import load_events, sha256_file

    source_run = args.source_run.resolve()
    output_run = args.output_run.resolve()
    if output_run.exists():
        parser.error("output run already exists; choose a fresh directory")
    if source_run == output_run or source_run in output_run.parents or output_run in source_run.parents:
        parser.error("source and output runs must be separate directories")
    if not output_run.name.startswith("compact-b200-"):
        parser.error("output run name must start with compact-b200-")
    source_paths = [source_run / "checkpoints" / name for name in ("last.pt", "best.pt")]
    for path in [*source_paths, source_run / "history.json", args.backbone_checkpoint, args.metadata]:
        if not path.is_file():
            parser.error(f"missing input: {path}")

    paths = {
        "annotations": PROJECT_ROOT / "data/raw/EPIC_100_train.csv",
        "train_split": PROJECT_ROOT / "data/processed/EPIC_100_train_participant_split.csv",
        "validation_split": PROJECT_ROOT / "data/processed/EPIC_100_validation_participant_split.csv",
        "raw_dir": args.raw_dir,
        "metadata": args.metadata,
        "backbone_checkpoint": args.backbone_checkpoint,
    }
    # Validate the staged videos/timelines before loading or writing checkpoints.
    subprocess.run([
        sys.executable, str(Path(__file__).resolve().with_name("check_sta2_metadata.py")),
        "--raw-dir", str(args.raw_dir),
        "--metadata-dir", str(args.metadata.parent),
        "--annotations", str(paths["annotations"]),
        "--video-info", str(PROJECT_ROOT / "data/raw/EPIC_100_video_info.csv"),
    ], cwd=PROJECT_ROOT, check=True)
    if args.metadata.name != "manifest.json":
        parser.error("metadata must be the verified manifest.json")

    config = yaml.safe_load(args.config.read_text())
    backbone_config = yaml.safe_load((PROJECT_ROOT / "configs/sta2/data_backbone.yaml").read_text())
    target_config = {
        **config,
        "paths": {key: str(path.resolve()) for key, path in paths.items()},
        "world_size": 1,
        "backbone_config": backbone_config,
        "metadata_sha256": sha256_file(args.metadata),
    }
    split_hashes = {key: sha256_file(paths[key]) for key in ("annotations", "train_split", "validation_split")}
    backbone_provenance = {
        "checkpoint_path": str(args.backbone_checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.backbone_checkpoint),
        "upstream": json.loads((PROJECT_ROOT / "configs/sta2/source_provenance.json").read_text()),
    }
    events = load_events(paths["annotations"], split="train", train_split=paths["train_split"], validation_split=paths["validation_split"])
    vocabulary = [list(pair) for pair in sorted(set(zip(events["verb_class"].astype(int), events["noun_class"].astype(int))))]
    history_text = (source_run / "history.json").read_text()
    history = json.loads(history_text)
    if not isinstance(history, list) or not history or int(history[-1]["epoch"]) != args.expected_epoch:
        parser.error("source history does not end at the expected completed epoch")

    output_run.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_run.name}.preparing-", dir=output_run.parent))
    source_hashes = {}
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(source_run), "output_run": str(output_run),
        "resume_epoch": args.expected_epoch + 1,
        "source_world_size": 2, "target_world_size": 1,
        "source_microbatch": 1, "target_microbatch": 2,
        "effective_global_batch_size": 16,
        "train_events": len(events),
        "source_configuration": None, "target_configuration": target_config,
        "note": "Weights, AdamW state, scheduler state, scores, patience and completed epoch retained. RNG uses source rank 0; continuation is not bitwise reproducible across hardware/software and batch distribution.",
        "checkpoints": {},
    }
    try:
        (temporary / "checkpoints").mkdir()
        for path in source_paths:
            digest = sha256_file(path)
            source_hashes[path] = digest
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if sha256_file(path) != digest:
                raise ValueError("source checkpoint changed while reading; use a stable completed run")
            epoch = int(checkpoint["epoch"])
            if (path.name == "last.pt" and epoch != args.expected_epoch) or epoch > args.expected_epoch:
                raise ValueError("source checkpoint epoch differs from expected history")
            if path.name == "last.pt":
                report["source_configuration"] = checkpoint["configuration"]
                report["optimizer_step"] = checkpoint["optimizer_step"]
                report["best_metric"] = checkpoint["best_metric"]
            elif checkpoint["configuration"] != report["source_configuration"]:
                raise ValueError("best and last checkpoint configurations differ")
            migrated = migrate_a100_checkpoint(
                checkpoint, configuration=target_config,
                backbone_provenance=backbone_provenance, split_hashes=split_hashes,
                action_vocabulary=vocabulary,
                source={"source_run": str(source_run), "source_checkpoint": str(path), "source_checkpoint_sha256": digest, "created_utc": report["created_utc"]},
            )
            destination = temporary / "checkpoints" / path.name
            torch.save(migrated, destination)
            report["checkpoints"][path.name] = {"source_sha256": digest, "target_sha256": sha256_file(destination), "epoch": epoch}
            del migrated, checkpoint
        if (source_run / "history.json").read_text() != history_text or any(sha256_file(path) != digest for path, digest in source_hashes.items()):
            raise ValueError("source run changed during migration; output was not published")
        (temporary / "history.json").write_text(history_text)
        (temporary / "migration.json").write_text(json.dumps(report, indent=2) + "\n")
        # Preserve source run manifests as provenance, with distinct filenames.
        for manifest in source_run.glob("run-manifest-*.json"):
            shutil.copy2(manifest, temporary / f"source-{manifest.name}")
        if output_run.exists():
            raise FileExistsError(output_run)
        temporary.rename(output_run)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"PASS: prepared {output_run}; resume starts at epoch {args.expected_epoch + 1}.")
    print("Original A100 run unchanged. See migration.json for hashes and permitted changes.")


if __name__ == "__main__":
    main()
