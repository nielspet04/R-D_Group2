"""Resume controls must preserve training state and stop on validation stalls."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from scripts.train_sta2 import parse_args
from src.evaluation import build_action_pairs
from src.sta2.training import build_optimizer, build_scheduler, fit
from tests.test_sta2 import test_sta2_training as fixtures


class EarlyStoppingResumeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.STA2TrainingTests()
        self.fixture.setUp()
        self.original = replace(self.fixture.config, max_epochs=20, early_stopping_patience=5)
        self.updated = replace(self.original, early_stopping_patience=2)

    def arguments(self, config, directory):
        model = self.fixture.make_model()
        optimizer = build_optimizer(model.head, config)
        scheduler = build_scheduler(optimizer, windows_per_epoch=1, config=config)
        batches = fixtures.TinyLoader(fixtures.make_batch(i, verb=i, noun=i) for i in range(2))
        return dict(
            model=model, optimizer=optimizer, scheduler=scheduler, config=config,
            train_loader=batches, validation_loader=batches,
            train_sampler=Mock(), validation_sampler=Mock(), train_dataset=Mock(),
            action_vocabulary=self.fixture.vocabulary,
            evaluation_action_pairs=build_action_pairs(np.arange(6), np.arange(6)),
            verb_prior=torch.full((6,), 1 / 6), noun_prior=torch.full((6,), 1 / 6),
            context=self.fixture.context, output_dir=Path(directory),
            resolved_config={"training": config.to_dict(), "world_size": 1},
            backbone_provenance={}, split_hashes={}, repository_root=fixtures.PROJECT_ROOT,
        )

    @staticmethod
    def validations(scores):
        return patch("src.sta2.training.validate_one_epoch", side_effect=[
            {"action_mt5r": score, "validation_events": 2} for score in scores
        ])

    def seed_run(self, directory, scores=(0.1, 0.2)):
        args = self.arguments(self.original, directory)
        with self.validations(scores), redirect_stdout(StringIO()):
            fit(**args, stop_after_epoch=len(scores))
        return Path(directory) / "checkpoints/last.pt"

    def test_resume_stops_after_two_ties_and_keeps_best_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.seed_run(directory)
            before = torch.load(checkpoint, weights_only=True)
            best_path = Path(directory) / "checkpoints/best.pt"
            best_bytes = best_path.read_bytes()
            args = self.arguments(self.updated, directory)
            output = StringIO()
            with self.validations((0.2, 0.2)) as validation, redirect_stdout(output):
                result = fit(**args, resume=checkpoint, stop_after_epoch=6, early_stopping_patience_override=2)
            self.assertEqual(validation.call_count, 2)
            self.assertEqual(result["completed_epoch"], 4)
            self.assertEqual([row["epoch"] for row in result["history"]], [1, 2, 3, 4])
            self.assertEqual(result["optimizer_step"], before["optimizer_step"] + 2)
            self.assertEqual(args["scheduler"].last_epoch, before["scheduler_state"]["last_epoch"] + 2)
            self.assertEqual(best_path.read_bytes(), best_bytes)
            last = torch.load(checkpoint, weights_only=True)
            self.assertEqual(last["epochs_without_improvement"], 2)
            self.assertEqual(last["configuration"]["training"]["early_stopping_patience"], 2)
            self.assertIn('"event": "resume_patience_override"', output.getvalue())
            self.assertIn('"event": "early_stopping"', output.getvalue())

    def test_improvement_resets_patience_and_epoch_six_is_hard_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.seed_run(directory)
            args = self.arguments(self.updated, directory)
            with self.validations((0.19, 0.21, 0.205, 0.204)), redirect_stdout(StringIO()):
                result = fit(**args, resume=checkpoint, stop_after_epoch=6, early_stopping_patience_override=2)
            self.assertEqual(result["completed_epoch"], 6)
            self.assertEqual(len(result["history"]), 6)
            best = torch.load(Path(directory) / "checkpoints/best.pt", weights_only=True)
            self.assertEqual(best["epoch"], 4)
            self.assertEqual(best["best_metric"], 0.21)
            self.assertEqual(args["config"].max_epochs, 20)

    def test_existing_nonimprovement_count_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.seed_run(directory, (0.1, 0.2, 0.19, 0.18))
            before = checkpoint.read_bytes()
            args = self.arguments(self.updated, directory)
            with patch("src.sta2.training.validate_one_epoch") as validation, redirect_stdout(StringIO()):
                result = fit(**args, resume=checkpoint, stop_after_epoch=6, early_stopping_patience_override=2)
            validation.assert_not_called()
            self.assertEqual(result["completed_epoch"], 4)
            self.assertEqual(checkpoint.read_bytes(), before)

    def test_patience_change_requires_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.seed_run(directory)
            before = checkpoint.read_bytes()
            with self.assertRaisesRegex(ValueError, "resume configuration differs"):
                fit(**self.arguments(self.updated, directory), resume=checkpoint, stop_after_epoch=6)
            self.assertEqual(checkpoint.read_bytes(), before)

    def test_override_does_not_allow_schedule_or_learning_rate_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.seed_run(directory)
            for key, value in (("learning_rate", 0.01), ("max_epochs", 10)):
                with self.subTest(key=key):
                    args = self.arguments(self.updated, directory)
                    args["resolved_config"] = deepcopy(args["resolved_config"])
                    args["resolved_config"]["training"][key] = value
                    with self.assertRaisesRegex(ValueError, "resume configuration differs"):
                        fit(**args, resume=checkpoint, stop_after_epoch=6, early_stopping_patience_override=2)

    def test_cli_exposes_patience_and_epoch_cap_separately(self):
        args = parse_args([
            "--backbone-checkpoint", "backbone.pt", "--raw-dir", "raw",
            "--metadata", "manifest.json", "--output-dir", "run",
            "--resume", "last.pt", "--early-stopping-patience", "2",
            "--stop-after-epoch", "6",
        ])
        self.assertEqual(args.early_stopping_patience, 2)
        self.assertEqual(args.stop_after_epoch, 6)


if __name__ == "__main__":
    unittest.main()
