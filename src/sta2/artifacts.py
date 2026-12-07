"""E5 adapters for E4 artifacts; inference and scoring remain in E4."""

from pathlib import Path

import numpy as np
import torch

from src.sta2.data import sha256_file
from src.sta2.action_scoring import (
    FALLBACK_REPRESENTATION, checked_pairs, event_order_sha256, validate_action_records,
)
from src.sta2.evaluation import (
    FALLBACK_STATUSES, VALID_STATUSES, action_vocabulary_sha256,
    merge_prediction_records,
)


PRIMARY_SCORE = "P(verb=v) * P(noun=n)"


def comparison_identity(annotations, train_split, validation_split, pairs):
    return {
        "split": "validation",
        "split_hashes": {
            "annotations": sha256_file(annotations),
            "train_split": sha256_file(train_split),
            "validation_split": sha256_file(validation_split),
        },
        "target_events_sha256": sha256_file(annotations),
        "valid_action_classes": len(pairs),
        "valid_action_vocabulary_sha256": action_vocabulary_sha256(pairs),
        "primary_action_score": PRIMARY_SCORE,
    }


def require_compatible(metadata, expected):
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"incompatible run metadata: {key}; expected {value!r}, got {metadata.get(key)!r}")


def action_retention_metadata(vocabulary, events):
    pairs = checked_pairs(vocabulary).tolist()
    return {"schema_version": 1, "representation": "cpu_fp32_logits",
            "fallback": FALLBACK_REPRESENTATION, "action_vocabulary": pairs,
            "action_vocabulary_sha256": action_vocabulary_sha256(pairs),
            "event_order_sha256": event_order_sha256(events), "reload_verified": True}


def load_prediction_artifact(path, events, expected, *, require_action_logits=False, action_vocabulary=None):
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or artifact.get("schema_version") not in (1, 2):
        raise ValueError("expected prediction artifact schema_version=1 or 2")
    rich = artifact["schema_version"] == 2
    if require_action_logits and not rich:
        raise ValueError("action scoring requires retained action logits (artifact schema_version=2)")
    metadata = artifact.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("prediction artifact lacks metadata")
    retention = metadata.get("action_retention")
    if rich:
        if metadata.get("schema_version") != 2:
            raise ValueError("retained artifact metadata must use schema_version=2")
        if not isinstance(retention, dict):
            raise ValueError("version 2 requires action_retention metadata")
        vocabulary = checked_pairs(retention.get("action_vocabulary")).tolist()
        if action_vocabulary is not None and vocabulary != checked_pairs(action_vocabulary).tolist():
            raise ValueError("retained ordered action vocabulary differs from checkpoint/training vocabulary")
        wanted = action_retention_metadata(vocabulary, events)
        if retention != wanted or retention["action_vocabulary_sha256"] != metadata.get("auxiliary_action_vocabulary_sha256"):
            raise ValueError("action retention vocabulary/order/reload metadata disagrees")
        for key in ("checkpoint_sha256", "backbone_sha256", "target_events_sha256",
                    "valid_action_vocabulary_sha256"):
            digest = metadata.get(key)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"retained artifact requires valid provenance hash: {key}")
        for key in ("annotations", "train_split", "validation_split"):
            digest = metadata.get("split_hashes", {}).get(key)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"retained artifact requires data provenance hash: {key}")
        inputs = metadata.get("inference_inputs", {})
        for key in ("backbone_config_sha256", "timing_manifest_sha256"):
            digest = inputs.get(key)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"retained artifact lacks inference provenance: {key}")
        if not inputs.get("raw_dir") or not inputs.get("timing_manifest"):
            raise ValueError("retained artifact lacks video/timing input identities")
    elif retention is not None:
        raise ValueError("basic schema cannot contain action retention metadata")
    require_compatible(metadata, expected)
    if metadata.get("fresh_reload_verified") is not True:
        raise ValueError("E4 fresh-reload verification is required")
    if metadata.get("primary_action_source") != "primary_verb_and_noun_heads":
        raise ValueError("primary predictions must come from verb and noun heads")
    configuration = metadata.get("checkpoint_configuration", {})
    mode = metadata.get("observed_only")
    if not isinstance(mode, bool) or configuration.get("experiment", {}).get("observed_only") is not mode:
        raise ValueError("observed_only disagrees with checkpoint configuration")
    head = configuration.get("head", {})
    if (head.get("num_verbs"), head.get("num_nouns")) != (97, 300):
        raise ValueError("course predictions require 97 verbs and 300 nouns")
    if not isinstance(artifact.get("predictions"), list):
        raise ValueError("prediction artifact requires a predictions list")
    records = []
    for supplied in artifact["predictions"]:
        record = dict(supplied)
        status = record.get("status")
        if status not in VALID_STATUSES or record.get("used_frequency_prior") is not (status in FALLBACK_STATUSES):
            raise ValueError("prediction status and frequency-fallback flag disagree")
        for name, size in (("verb_probabilities", 97), ("noun_probabilities", 300)):
            vector = record.get(name)
            if not isinstance(vector, torch.Tensor) or vector.shape != (size,):
                raise ValueError(f"{name} must have shape [{size}]")
            if vector.dtype != torch.float32:
                raise ValueError(f"{name} must use FP32")
            record[name] = vector.numpy().copy()
        if rich:
            if "action_logits" not in record:
                raise ValueError("retained action_logits missing from event")
            vector = record["action_logits"]
            if vector is not None:
                if (not isinstance(vector, torch.Tensor) or vector.dtype != torch.float32
                        or vector.shape != (len(vocabulary),) or vector.layout != torch.strided):
                    raise ValueError("action_logits must be a CPU FP32 vector matching vocabulary dimension")
                record["action_logits"] = vector.numpy().copy()
        elif "action_logits" in record:
            raise ValueError("basic artifacts cannot silently contain retained action logits")
        # Ignore saved auxiliary/ranking diagnostics and recompute primary metrics.
        records.append(record)
    if rich:
        validate_action_records(records, len(vocabulary))
        if [row["row_index"] for row in records] != events.row_index.tolist():
            raise ValueError("retained artifact event order differs from input table")
    return metadata, merge_prediction_records(records, events, world_size=1)


def verify_fallbacks(records, priors):
    for record in records:
        if record["used_frequency_prior"]:
            for name, prior in zip(("verb_probabilities", "noun_probabilities"), priors):
                if not np.array_equal(record[name], prior):
                    raise ValueError(f"fallback differs from verified training prior: {record['narration_id']} {name}")


def blend_marginal_records(left, right, events, priors):
    """Derive a fixed basic blend from verified sources; retain no action logits."""
    left = merge_prediction_records(left, events, world_size=1)
    right = merge_prediction_records(right, events, world_size=1)
    verify_fallbacks(left, priors)
    verify_fallbacks(right, priors)
    result = []
    keys = ('row_index', 'narration_id', 'verb_label', 'noun_label', 'status', 'used_frequency_prior')
    for a, b in zip(left, right):
        if any(a.get(key) != b.get(key) for key in keys):
            raise ValueError(f"blend event/context mismatch: {a['narration_id']}")
        row = {key: a[key] for key in keys}
        for field in ('verb_probabilities', 'noun_probabilities'):
            if a['used_frequency_prior']:
                if not np.array_equal(a[field], b[field]):
                    raise ValueError(f"blend prior mismatch: {a['narration_id']}")
                row[field] = a[field].copy()
            else:
                row[field] = (a[field] + b[field]) * np.float32(0.5)
        result.append(row)
    return merge_prediction_records(result, events, world_size=1)
