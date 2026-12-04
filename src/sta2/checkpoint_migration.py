"""Validate the explicit two-A100 to one-B200 checkpoint conversion.

No tensor values are modified. The normal trainer's strict resume checks remain
in place; only a separate, documented checkpoint copy is converted.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


def migrate_a100_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    configuration: Mapping[str, Any],
    backbone_provenance: Mapping[str, Any],
    split_hashes: Mapping[str, str],
    action_vocabulary: list[list[int]],
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a new checkpoint mapping after validating permitted differences."""
    required = {
        "schema_version", "head_state", "optimizer_state", "scheduler_state",
        "epoch", "optimizer_step", "rng_states", "configuration",
        "backbone_provenance", "split_hashes", "action_vocabulary",
        "best_metric", "epochs_without_improvement", "git_commit", "git_dirty",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"checkpoint missing fields: {sorted(missing)}")
    if checkpoint["schema_version"] != 1 or int(checkpoint["epoch"]) < 1:
        raise ValueError("requires a schema-1 completed-epoch checkpoint")
    if checkpoint.get("sampler_epoch", checkpoint["epoch"]) != checkpoint["epoch"]:
        raise ValueError("sampler epoch differs from the completed epoch")
    if checkpoint["split_hashes"] != dict(split_hashes):
        raise ValueError("annotation or split hashes changed")
    if checkpoint["action_vocabulary"] != action_vocabulary:
        raise ValueError("training action vocabulary changed")

    old = deepcopy(checkpoint["configuration"])
    new = deepcopy(dict(configuration))
    if old.get("world_size") != 2 or new.get("world_size") != 1:
        raise ValueError("only two-GPU to one-GPU migration is supported")
    if old["training"]["microbatch_size"] != 1 or new["training"]["microbatch_size"] != 2:
        raise ValueError("requires source microbatch 1 and target microbatch 2")
    if any(c["training"]["effective_global_batch_size"] != 16 for c in (old, new)):
        raise ValueError("effective global batch must remain 16")
    if old.get("final_training") is not None or new.get("final_training") is not None:
        raise ValueError("this migration is for development training")

    # Hashes authenticate relocated files. All other configuration must match,
    # including depth, preprocessing, BF16, schedule and metadata contents.
    old_paths = old.pop("paths")
    new_paths = new.pop("paths")
    expected_paths = {
        "annotations", "train_split", "validation_split", "raw_dir",
        "metadata", "backbone_checkpoint",
    }
    if set(old_paths) != expected_paths or set(new_paths) != expected_paths:
        raise ValueError("unexpected run path fields")
    old["world_size"] = new["world_size"]
    old["training"]["microbatch_size"] = new["training"]["microbatch_size"]
    if old != new:
        raise ValueError("configuration changed beyond world size, microbatch and verified paths")

    old_backbone = dict(checkpoint["backbone_provenance"])
    new_backbone = dict(backbone_provenance)
    old_backbone.pop("checkpoint_path", None)
    new_backbone.pop("checkpoint_path", None)
    if old_backbone != new_backbone:
        raise ValueError("backbone checkpoint hash or upstream provenance changed")

    states = checkpoint["rng_states"]
    if len(states) != 2:
        raise ValueError("expected RNG states for both source ranks")
    rng = dict(states[0])
    if len(rng.get("cuda", [])) not in (1, 2):
        raise ValueError("source rank 0 lacks the expected CUDA RNG state")
    # Rank 0's CPU/Python/NumPy state and first visible GPU seed the new rank.
    # set_rng_state_all must not receive a state for a nonexistent second GPU.
    rng["cuda"] = [rng["cuda"][0]]

    return {
        **checkpoint,
        "configuration": deepcopy(dict(configuration)),
        "backbone_provenance": deepcopy(dict(backbone_provenance)),
        "rng_states": [rng],
        "migration": {
            **dict(source),
            "kind": "two-a100-to-one-b200",
            "source_configuration": deepcopy(checkpoint["configuration"]),
            "rng_policy": "retain source rank 0 and its first visible CUDA generator",
            "numerical_reproducibility": "not bitwise reproducible across hardware, Torch version and batch distribution",
        },
    }
