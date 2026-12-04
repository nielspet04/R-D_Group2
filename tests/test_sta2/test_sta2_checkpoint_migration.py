"""CPU-only validation of permitted checkpoint migration and state retention."""

from copy import deepcopy
import unittest

from src.sta2.checkpoint_migration import migrate_a100_checkpoint


class CheckpointMigrationTests(unittest.TestCase):
    def setUp(self):
        self.old = {
            "schema_version": 1,
            "training": {
                "microbatch_size": 1, "effective_global_batch_size": 16,
                "learning_rate": 0.0001, "max_epochs": 20, "bf16": True,
            },
            "head": {"depth": 2},
            "data": {"workers_per_rank": 2},
            "experiment": {"observed_only": False},
            "world_size": 2,
            "backbone_config": {"crop_size": 384},
            "metadata_sha256": "same-audit-hash",
            "paths": {key: f"/old/{key}" for key in (
                "annotations", "train_split", "validation_split", "raw_dir",
                "metadata", "backbone_checkpoint",
            )},
        }
        self.new = deepcopy(self.old)
        self.new["world_size"] = 1
        self.new["training"]["microbatch_size"] = 2
        self.new["paths"] = {key: f"/new/{key}" for key in self.old["paths"]}
        self.provenance = {
            "checkpoint_path": "/old/backbone_checkpoint",
            "checkpoint_sha256": "same-backbone-hash", "upstream": {"revision": "abc"},
        }
        self.new_provenance = {**self.provenance, "checkpoint_path": "/new/backbone_checkpoint"}
        self.checkpoint = {
            "schema_version": 1, "epoch": 1, "sampler_epoch": 1,
            "optimizer_step": 3736, "head_state": {"weight": [1.5, 2.5]},
            "optimizer_state": {"step": 3736, "exp_avg": [0.1]},
            "scheduler_state": {"last_epoch": 3736, "base_lrs": [0.0001]},
            "configuration": self.old, "backbone_provenance": self.provenance,
            "split_hashes": {"train_split": "same-split"},
            "action_vocabulary": [[0, 0], [1, 1]],
            "best_metric": 0.058569509, "epochs_without_improvement": 0,
            "rng_states": [
                {"python": "rank0-python", "numpy": "rank0-numpy", "torch": b"rank0-cpu", "cuda": [b"rank0-gpu0", b"rank0-gpu1"]},
                {"python": "rank1-python", "numpy": "rank1-numpy", "torch": b"rank1-cpu", "cuda": [b"rank1-gpu0", b"rank1-gpu1"]},
            ],
            "git_commit": "old-commit", "git_dirty": False,
        }

    def migrate(self, **overrides):
        args = dict(
            configuration=self.new, backbone_provenance=self.new_provenance,
            split_hashes=self.checkpoint["split_hashes"],
            action_vocabulary=self.checkpoint["action_vocabulary"],
            source={"source_checkpoint_sha256": "source-sha"},
        )
        return migrate_a100_checkpoint(self.checkpoint, **{**args, **overrides})

    def test_retains_weights_optimizer_schedule_epoch_score_and_source(self):
        before = deepcopy(self.checkpoint)
        migrated = self.migrate()
        self.assertEqual(self.checkpoint, before)
        for key in ("head_state", "optimizer_state", "scheduler_state"):
            self.assertIs(migrated[key], self.checkpoint[key])
        for key in ("epoch", "sampler_epoch", "optimizer_step", "best_metric", "epochs_without_improvement"):
            self.assertEqual(migrated[key], self.checkpoint[key])
        self.assertEqual(migrated["configuration"], self.new)
        self.assertEqual(migrated["backbone_provenance"], self.new_provenance)
        self.assertEqual(migrated["migration"]["source_configuration"], self.old)
        self.assertEqual(migrated["migration"]["source_checkpoint_sha256"], "source-sha")

    def test_keeps_only_rank_zero_first_cuda_generator(self):
        migrated = self.migrate()
        self.assertEqual(migrated["rng_states"], [{
            **self.checkpoint["rng_states"][0], "cuda": [b"rank0-gpu0"],
        }])
        self.assertEqual(len(self.checkpoint["rng_states"]), 2)
        self.assertEqual(len(self.checkpoint["rng_states"][0]["cuda"]), 2)

    def test_rejects_changed_training_or_model_semantics(self):
        changes = (
            ("training", "learning_rate", 0.001),
            ("training", "max_epochs", 10),
            ("training", "bf16", False),
            ("head", "depth", 4),
            ("experiment", "observed_only", True),
            ("backbone_config", "crop_size", 224),
        )
        for section, key, value in changes:
            with self.subTest(section=section, key=key):
                config = deepcopy(self.new)
                config[section][key] = value
                with self.assertRaisesRegex(ValueError, "configuration changed"):
                    self.migrate(configuration=config)

    def test_rejects_different_metadata_content(self):
        self.new["metadata_sha256"] = "rebuilt-audit"
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.migrate()

    def test_rejects_changed_backbone_split_or_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "backbone"):
            self.migrate(backbone_provenance={**self.new_provenance, "checkpoint_sha256": "different"})
        with self.assertRaisesRegex(ValueError, "split hashes"):
            self.migrate(split_hashes={"train_split": "different"})
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.migrate(action_vocabulary=[[0, 0]])

    def test_rejects_changed_effective_batch_and_unsupported_topology(self):
        self.new["training"]["effective_global_batch_size"] = 32
        with self.assertRaisesRegex(ValueError, "global batch"):
            self.migrate()
        self.new["training"]["effective_global_batch_size"] = 16
        self.new["world_size"] = 2
        with self.assertRaisesRegex(ValueError, "two-GPU to one-GPU"):
            self.migrate()

    def test_rejects_incomplete_checkpoint_or_rng_state(self):
        self.checkpoint["rng_states"] = self.checkpoint["rng_states"][:1]
        with self.assertRaisesRegex(ValueError, "both source ranks"):
            self.migrate()
        del self.checkpoint["optimizer_state"]
        with self.assertRaisesRegex(ValueError, "missing fields"):
            self.migrate()


if __name__ == "__main__":
    unittest.main()
