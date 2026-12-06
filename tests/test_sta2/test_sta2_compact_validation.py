"""Compact validation publication requires reload, identity, score and coverage."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import verify_sta2_compact_validation as compact
from src.sta2.data import sha256_file
from src.sta2.head import AnticipationHead
from tests.test_sta2 import test_sta2_actions as fixtures


class CompactValidationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ActionPipelineTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        args = self.fixture.eval_args
        checkpoint = torch.load(args.checkpoint, weights_only=True)
        checkpoint["epoch"] = 2
        checkpoint["sampler_epoch"] = 2
        checkpoint["configuration"]["head"]["depth"] = 2
        checkpoint["head_state"] = AnticipationHead(
            embed_dim=8, num_actions=len(self.fixture.vocabulary), num_verbs=97,
            num_nouns=300, num_heads=2, mlp_ratio=2, depth=2,
            use_activation_checkpointing=False,
        ).state_dict()
        checkpoint["configuration"]["paths"] = {
            key: str(getattr(args, key).resolve()) for key in (
                "annotations", "train_split", "validation_split", "raw_dir", "metadata", "backbone_checkpoint",
            )
        }
        torch.save(checkpoint, args.checkpoint)
        with redirect_stdout(StringIO()):
            self.result = self.fixture.run_evaluation()
        self.args = SimpleNamespace(**vars(args), share_root=self.fixture.root / "shared", source_dir=args.output_dir)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for key, value in {
            "EXPECTED_CHECKPOINT": sha256_file(args.checkpoint),
            "EXPECTED_EVENTS": 6, "EXPECTED_TRAIN_EVENTS": 110,
            "EXPECTED_FALLBACKS": 1, "EXPECTED_SCORE": self.result["action_mt5r"],
        }.items():
            self.stack.enter_context(patch.object(compact, key, value))
        self.context = compact.context(self.args)

    def test_publishes_only_verified_files_and_preserves_sources(self):
        source_hashes = {name: sha256_file(self.args.source_dir / name) for name in ("predictions.pt", "metrics.json")}
        checkpoint_hash = sha256_file(self.args.checkpoint)
        with patch.object(compact, "grant_access") as permissions:
            result = compact.publish(self.args, self.context)
        destination = Path(result["directory"])
        self.assertEqual(result["validation_events"], 6)
        self.assertEqual(result["prior_fallback_count"], 1)
        self.assertFalse(result["reused"])
        self.assertEqual(sha256_file(destination / "predictions.pt"), source_hashes["predictions.pt"])
        self.assertEqual(result["metrics_sha256"], sha256_file(destination / "metrics.json"))
        metrics = json.loads((destination / "metrics.json").read_text())
        self.assertEqual(metrics["predictions_path"], str(destination / "predictions.pt"))
        self.assertEqual(metrics["metrics_path"], str(destination / "metrics.json"))
        self.assertEqual(metrics["source_predictions_path"], str((self.args.source_dir / "predictions.pt").resolve()))
        report = json.loads((destination / "verification.json").read_text())
        self.assertEqual(report["source_metrics_sha256"], source_hashes["metrics.json"])
        self.assertTrue(report["fresh_reload_verified"])
        permissions.assert_called_once()
        for name, digest in source_hashes.items():
            self.assertEqual(sha256_file(self.args.source_dir / name), digest)
        self.assertEqual(sha256_file(self.args.checkpoint), checkpoint_hash)
        for line in (destination / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            self.assertEqual(sha256_file(destination / name), digest)

    def test_reuses_valid_existing_publication_without_overwriting(self):
        with patch.object(compact, "grant_access"):
            first = compact.publish(self.args, self.context)
            destination = Path(first["directory"])
            before = {path.name: sha256_file(path) for path in destination.iterdir()}
            again = compact.publish(self.args, self.context)
        self.assertTrue(again["reused"])
        self.assertEqual(before, {path.name: sha256_file(path) for path in destination.iterdir()})

    def test_discovers_and_publishes_existing_private_predictions(self):
        with patch.object(compact, "grant_access"):
            result = compact.reuse_private_predictions(self.args, self.context, self.fixture.root)
        self.assertIsNotNone(result)
        self.assertTrue((Path(result["directory"]) / "predictions.pt").is_file())

    def test_matching_but_inconsistent_private_predictions_block_duplicate_inference(self):
        path = self.args.source_dir / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["action_mt5r"] = self.result["action_mt5r"] + 0.1
        path.write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "recomputed metric"):
            compact.reuse_private_predictions(self.args, self.context, self.fixture.root)

    def test_wrong_score_or_fallback_contract_never_publishes(self):
        for key, value in (("EXPECTED_SCORE", self.result["action_mt5r"] + 0.1), ("EXPECTED_FALLBACKS", 2)):
            with self.subTest(key=key), patch.object(compact, key, value), patch.object(compact, "grant_access") as permissions:
                with self.assertRaises(ValueError):
                    compact.publish(self.args, self.context)
                permissions.assert_not_called()
                self.assertFalse((self.args.share_root / compact.PUBLISHED_NAME).exists())

    def test_inconsistent_metrics_or_unverified_reload_are_rejected(self):
        metrics_path = self.args.source_dir / "metrics.json"
        original_metrics = metrics_path.read_text()
        metrics = json.loads(original_metrics)
        metrics["prior_fallback_count"] = 2
        metrics_path.write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "recomputed metric"):
            compact.verify_results(self.args.source_dir, self.context)
        metrics_path.write_text(original_metrics)
        path = self.args.source_dir / "predictions.pt"
        artifact = torch.load(path, weights_only=True)
        artifact["metadata"]["fresh_reload_verified"] = False
        torch.save(artifact, path)
        with self.assertRaisesRegex(ValueError, "reload verification"):
            compact.verify_results(self.args.source_dir, self.context)

    def test_recorded_path_and_manifest_changes_are_rejected(self):
        original = self.args.raw_dir
        self.args.raw_dir = original / "different"
        with self.assertRaisesRegex(ValueError, "input path differs"):
            compact.context(self.args)
        self.args.raw_dir = original
        self.args.metadata.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "manifest contents differ"):
            compact.context(self.args)

    def test_acl_failure_leaves_no_partial_publication(self):
        with patch.object(compact, "grant_access", side_effect=RuntimeError("ACL unavailable")):
            with self.assertRaisesRegex(RuntimeError, "ACL unavailable"):
                compact.publish(self.args, self.context)
        self.assertFalse((self.args.share_root / compact.PUBLISHED_NAME).exists())
        self.assertFalse(list(self.args.share_root.glob(".*.preparing-*")))


if __name__ == "__main__":
    unittest.main()
