"""Exercise converted checkpoint serialization and normal strict epoch-2 resume."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

from scripts import migrate_sta2_a100_to_b200 as migration_cli
from src.evaluation import build_action_pairs
from src.sta2.checkpoint_migration import migrate_a100_checkpoint
from src.sta2.training import STA2TrainingConfig, build_optimizer, build_scheduler, fit
from tests.test_sta2 import test_sta2_training as fixtures
from tests.test_sta2 import test_sta2_checkpoint_migration as migration_fixtures


class MigrationResumeTests(unittest.TestCase):
    def test_cli_validates_staged_data_and_refuses_overwriting_a_run(self):
        real_root = Path(__file__).resolve().parents[2]

        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            for name in ("data/raw", "data/processed", "configs/sta2", "raw", "metadata", "results/sta2/source/checkpoints"):
                (root / name).mkdir(parents=True)
            columns = "narration_id,participant_id,video_id,start_timestamp,verb_class,noun_class\n"
            train = "P01_01_0,P01,P01_01,00:00:05.000,0,0\n"
            validation = "P02_01_0,P02,P02_01,00:00:05.000,1,1\n"
            files = {
                "data/raw/EPIC_100_train.csv": columns + train + validation,
                "data/processed/EPIC_100_train_participant_split.csv": columns + train,
                "data/processed/EPIC_100_validation_participant_split.csv": columns + validation,
                "data/raw/EPIC_100_video_info.csv": "video_id,fps\nP01_01,30\nP02_01,30\n",
                "configs/sta2/source_provenance.json": '{"revision":"same"}',
            }
            for name, value in files.items():
                (root / name).write_text(value)
            manifest = {
                "schema_version": 1, "complete": True,
                "time_origin": "source PTS; verified zero origin",
                "annotations_sha256": sha(root / "data/raw/EPIC_100_train.csv"),
                "video_info_sha256": sha(root / "data/raw/EPIC_100_video_info.csv"),
                "videos": {},
            }
            for video_id in ("P01_01", "P02_01"):
                video = root / "raw" / f"{video_id}.mp4"
                # Identity-only audit fixture: the migration does not decode video.
                video.write_bytes(b"identity-only-fixture")
                timeline = root / "metadata" / f"{video_id}.npz"
                np.savez(timeline, pts=np.array([0, 1], dtype=np.int64))
                manifest["videos"][video_id] = dict(
                    status="ok", supplied_fps="30", size_bytes=video.stat().st_size,
                    mtime_ns=video.stat().st_mtime_ns, timeline=timeline.name,
                    timeline_sha256=sha(timeline), frame_count=2, time_base="1/30",
                )
            metadata = root / "metadata/manifest.json"
            metadata.write_text(json.dumps(manifest))
            backbone = root / "backbone.pt"
            backbone.write_bytes(b"identity-only-backbone")
            for name in ("compact_b200.yaml", "data_backbone.yaml"):
                (root / "configs/sta2" / name).write_bytes((real_root / "configs/sta2" / name).read_bytes())
            paths = dict(
                annotations=root / "data/raw/EPIC_100_train.csv",
                train_split=root / "data/processed/EPIC_100_train_participant_split.csv",
                validation_split=root / "data/processed/EPIC_100_validation_participant_split.csv",
                raw_dir=root / "raw", metadata=metadata, backbone_checkpoint=backbone,
            )
            target = {
                **yaml.safe_load((root / "configs/sta2/compact_b200.yaml").read_text()),
                "paths": {key: str(path.resolve()) for key, path in paths.items()},
                "world_size": 1,
                "backbone_config": yaml.safe_load((root / "configs/sta2/data_backbone.yaml").read_text()),
                "metadata_sha256": sha(metadata),
            }
            old = deepcopy(target)
            old["world_size"] = 2
            old["training"]["microbatch_size"] = 1
            old["paths"]["metadata"] = "/old/lustre/metadata/manifest.json"
            old["paths"]["raw_dir"] = "/old/lustre/raw"
            fixture = migration_fixtures.CheckpointMigrationTests()
            fixture.setUp()
            checkpoint = {
                **fixture.checkpoint, "configuration": old,
                "split_hashes": {key: sha(paths[key]) for key in ("annotations", "train_split", "validation_split")},
                "action_vocabulary": [[0, 0]],
                "backbone_provenance": {"checkpoint_path": str(backbone.resolve()), "checkpoint_sha256": sha(backbone), "upstream": {"revision": "same"}},
            }
            source = root / "results/sta2/source"
            for name in ("last.pt", "best.pt"):
                torch.save(checkpoint, source / "checkpoints" / name)
            (source / "history.json").write_text('[{"epoch":1,"action_mt5r":0.058569509}]')
            source_hashes = {path: sha(path) for path in source.rglob("*") if path.is_file()}
            output = root / "results/sta2/compact-b200-migrated"
            args = [
                "--source-run", str(source), "--output-run", str(output), "--expected-epoch", "1",
                "--raw-dir", str(root / "raw"), "--metadata", str(metadata),
                "--backbone-checkpoint", str(backbone), "--config", str(root / "configs/sta2/compact_b200.yaml"),
            ]
            with patch.object(migration_cli, "PROJECT_ROOT", root):
                migration_cli.main(args)
                with self.assertRaises(SystemExit) as failure:
                    migration_cli.main(args)
                self.assertEqual(failure.exception.code, 2)
            result = torch.load(output / "checkpoints/last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(result["configuration"], target)
            self.assertEqual(result["epoch"], 1)
            self.assertEqual(result["optimizer_step"], checkpoint["optimizer_step"])
            self.assertTrue(all(sha(path) == digest for path, digest in source_hashes.items()))
            self.assertEqual(json.loads((output / "migration.json").read_text())["resume_epoch"], 2)

    @patch("src.sta2.training.torch.cuda.is_available", return_value=False)
    def test_converted_checkpoint_resumes_epoch_two_with_adamw_and_schedule(self, _cuda):
        fixture = fixtures.STA2TrainingTests()
        fixture.setUp()
        source_config = STA2TrainingConfig(
            max_epochs=20, microbatch_size=1, effective_global_batch_size=16, bf16=False,
        )
        target_config = replace(source_config, microbatch_size=2)
        identity = migration_fixtures.CheckpointMigrationTests()
        identity.setUp()
        identity.old["training"] = source_config.to_dict()
        identity.new["training"] = target_config.to_dict()
        source_model = fixture.make_model()
        optimizer = build_optimizer(source_model.head, source_config)
        scheduler = build_scheduler(optimizer, windows_per_epoch=1, config=source_config)
        batches = fixtures.TinyLoader(fixtures.make_batch(i, verb=i % 6, noun=i % 6) for i in range(16))
        common = dict(
            train_sampler=Mock(), validation_sampler=Mock(), train_dataset=Mock(),
            action_vocabulary=fixture.vocabulary,
            evaluation_action_pairs=build_action_pairs(np.arange(6), np.arange(6)),
            verb_prior=torch.full((6,), 1 / 6), noun_prior=torch.full((6,), 1 / 6),
            context=fixture.context, repository_root=fixtures.PROJECT_ROOT,
            split_hashes=identity.checkpoint["split_hashes"],
        )
        with tempfile.TemporaryDirectory() as directory:
            source_run = Path(directory) / "source"
            fit(
                **common, model=source_model, train_loader=batches, validation_loader=batches,
                optimizer=optimizer, scheduler=scheduler, config=source_config,
                output_dir=source_run, resolved_config=identity.old,
                backbone_provenance=identity.provenance, stop_after_epoch=1,
            )
            original_bytes = (source_run / "checkpoints/last.pt").read_bytes()
            raw = torch.load(source_run / "checkpoints/last.pt", map_location="cpu", weights_only=True)
            # CPU fixture simulates two source ranks and two visible CUDA generators.
            rank_zero = {**raw["rng_states"][0], "cuda": [torch.zeros(16, dtype=torch.uint8)] * 2}
            raw["rng_states"] = [rank_zero, deepcopy(rank_zero)]
            migrated = migrate_a100_checkpoint(
                raw, configuration=identity.new, backbone_provenance=identity.new_provenance,
                split_hashes=raw["split_hashes"], action_vocabulary=raw["action_vocabulary"],
                source={"source_checkpoint_sha256": "fixture-sha"},
            )
            target_run = Path(directory) / "target"
            (target_run / "checkpoints").mkdir(parents=True)
            for name in ("last.pt", "best.pt"):
                torch.save(migrated, target_run / "checkpoints" / name)
            (target_run / "history.json").write_bytes((source_run / "history.json").read_bytes())
            reloaded = torch.load(target_run / "checkpoints/last.pt", map_location="cpu", weights_only=True)
            for name, value in raw["head_state"].items():
                self.assertTrue(torch.equal(value, reloaded["head_state"][name]))
            for parameter, values in raw["optimizer_state"]["state"].items():
                for name, value in values.items():
                    self.assertTrue(torch.equal(value, reloaded["optimizer_state"]["state"][parameter][name]))
            self.assertEqual(raw["scheduler_state"], reloaded["scheduler_state"])

            target_model = fixture.make_model()
            target_optimizer = build_optimizer(target_model.head, target_config)
            target_scheduler = build_scheduler(target_optimizer, windows_per_epoch=1, config=target_config)
            class PairedLoader(fixtures.TinyLoader):
                @property
                def dataset(self):
                    return range(sum(batch["video"].shape[0] for batch in self))

            paired = PairedLoader(
                {key: torch.cat([batches[i][key], batches[i + 1][key]]) for key in batches[i]}
                for i in range(0, len(batches), 2)
            )
            result = fit(
                **common, model=target_model, train_loader=paired, validation_loader=paired,
                optimizer=target_optimizer, scheduler=target_scheduler, config=target_config,
                output_dir=target_run, resolved_config=identity.new,
                backbone_provenance=identity.new_provenance,
                resume=target_run / "checkpoints/last.pt", stop_after_epoch=2,
            )
            self.assertEqual(result["completed_epoch"], 2)
            self.assertEqual(result["optimizer_step"], raw["optimizer_step"] + 1)
            self.assertEqual([row["epoch"] for row in result["history"]], [1, 2])
            self.assertEqual(target_scheduler.last_epoch, raw["scheduler_state"]["last_epoch"] + 1)
            self.assertEqual((source_run / "checkpoints/last.pt").read_bytes(), original_bytes)
            self.assertEqual(json.loads((source_run / "history.json").read_text())[-1]["epoch"], 1)


if __name__ == "__main__":
    unittest.main()
