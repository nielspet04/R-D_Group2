"""Handoff snapshots must query the correct cluster and collect resumed logs."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import collect_sta2_handoff


class HandoffTests(unittest.TestCase):
    def collect(self, cluster=None):
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                job_id = "11988986"
                previous_job = "11985150"
                run = Path("results/sta2/compact-b200-fixture")
                (run / "checkpoints").mkdir(parents=True)
                torch.save({"epoch": 2, "best_metric": 0.07795323199984491, "git_commit": "checkpoint-revision", "git_dirty": False}, run / "checkpoints/best.pt")
                (run / "history.json").write_text(json.dumps([
                    {"epoch": epoch, "train_seconds": 20, "validation_seconds": 3, "epoch_seconds": 24}
                    for epoch in (1, 2, 3, 4)
                ]))
                for job in (job_id, previous_job):
                    (run / f"run-manifest-{job}.json").write_text("{}")
                (run / "source-run-manifest-62936500.json").write_text('{"world_size":2}')
                (run / "migration.json").write_text('{"resume_epoch":2}')
                Path("logs").mkdir()
                gpu = "b200" if cluster == "mindwell" else "a100-timing"
                for job in (job_id, previous_job):
                    Path(f"logs/sta2-compact-{gpu}-{job}.out").write_text("fixture log")
                calls = []

                def command(arguments):
                    calls.append(arguments)
                    stdout = f"{job_id}|COMPLETED|44727|start|end|0:0|cpu=8\n" if arguments[0] == "sacct" else ""
                    return {"command": arguments, "returncode": 0, "stdout": stdout, "stderr": ""}

                args = ["--job-id", job_id, "--run-dir", str(run)]
                if cluster is not None:
                    args += ["--cluster", cluster]
                with patch.object(collect_sta2_handoff, "command", side_effect=command), redirect_stdout(StringIO()):
                    collect_sta2_handoff.main(args)
                destination, = Path("results/sta2/handoffs").iterdir()
                report = json.loads((destination / "handoff.json").read_text())
                self.assertEqual(report["checkpoint_epoch"], 2)
                self.assertEqual(report["scheduler_state"], "COMPLETED")
                self.assertEqual(report["missing_files"], [])
                self.assertTrue(report["best_epoch_present_in_copied_history"])
                self.assertEqual((destination / "best.pt").read_bytes(), (run / "checkpoints/best.pt").read_bytes())
                self.assertTrue((destination / "migration.json").exists())
                self.assertTrue((destination / "source-run-manifest-62936500.json").exists())
                for job in (job_id, previous_job):
                    self.assertTrue((destination / f"sta2-compact-{gpu}-{job}.out").exists())
                self.assertTrue(all(row["estimated_credits"] is None for row in report["epoch_timing"]))
                expected_cluster = cluster or "wice"
                self.assertEqual(report["cluster"], expected_cluster)
                for arguments in calls:
                    if arguments[0] in {"squeue", "sacct"}:
                        self.assertEqual(arguments[arguments.index("-M") + 1], expected_cluster)
            finally:
                os.chdir(original_directory)

    def test_mindwell_collects_b200_and_migration_provenance(self):
        self.collect("mindwell")

    def test_default_wice_retains_a100_timing_log_support(self):
        self.collect()


if __name__ == "__main__":
    unittest.main()
