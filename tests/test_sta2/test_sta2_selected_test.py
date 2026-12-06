"""CPU coverage of selected test-job guards, independent of VSC or GPUs."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import sta2_selected_test as job


class SelectedTestJobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.paths = {}
        for key in job.input_paths():
            path = self.root / key
            if key == 'RAW_DIR':
                path.mkdir()
            else:
                path.write_text(key)
            self.paths[key] = path
        for name in job.RUNTIME_FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.evidence = self.root / 'selection.json'
        self.evidence.write_text(json.dumps({'source_sha256': {
            str(self.paths['BACKBONE']): job.sha256(self.paths['BACKBONE'])}}))
        self.report_path = self.root / 'preflight.json'
        self.report = {
            'preflight_passed': True, 'reusable_predictions': [],
            'checkpoint_sha256': job.sha256(self.paths['STA_CKPT']),
            'course_test': {'sha256': job.sha256(self.paths['COURSE_TEST']), 'events': 9668,
                            'path': str(self.paths['COURSE_TEST'])},
            'predecode_context_counts': {'video_error': 0, 'no_context': 28},
            'paths': {key: str(path) for key, path in self.paths.items() if key != 'COURSE_TEST'},
            'backbone_config_sha256': job.sha256(self.paths['BACKBONE_CONFIG']),
            'metadata_sha256': job.sha256(self.paths['METADATA']),
            'verified': {'split_hashes': {field: job.sha256(self.paths[key]) for key, field in
                (('ANNOTATIONS', 'annotations'), ('TRAIN_SPLIT', 'train_split'), ('VAL_SPLIT', 'validation_split'))}},
            'selected_recipe': {'action_weight': 0.5, 'validation_evidence': str(self.evidence),
                                'validation_evidence_sha256': job.sha256(self.evidence)},
            'runtime_source_sha256': {name: job.sha256(self.root / name) for name in job.RUNTIME_FILES},
        }
        self.enterContext(patch.object(job, 'CHECKPOINT_SHA256', self.report['checkpoint_sha256']))
        self.enterContext(patch.object(job, 'COURSE_SHA256', self.report['course_test']['sha256']))

    def verify(self, report=None):
        self.report_path.write_text(json.dumps(self.report if report is None else report))
        return job.verify_preflight(self.report_path, paths=self.paths, root=self.root)

    def test_preflight_accepts_frozen_inputs_and_rejects_reuse_or_bad_coverage(self):
        self.assertEqual(self.verify(), self.report)
        for field, value in (('preflight_passed', False), ('reusable_predictions', ['existing.pt'])):
            changed = copy.deepcopy(self.report)
            changed[field] = value
            with self.assertRaisesRegex(ValueError, 'passing CPU preflight'):
                self.verify(changed)
        changed = copy.deepcopy(self.report)
        changed['course_test']['events'] = 7450
        with self.assertRaisesRegex(ValueError, 'course test identity'):
            self.verify(changed)
        changed = copy.deepcopy(self.report)
        changed['predecode_context_counts']['video_error'] = 1
        with self.assertRaisesRegex(ValueError, 'media/audit'):
            self.verify(changed)

    def test_preflight_rejects_changed_sources_evidence_splits_and_paths(self):
        for path, error in ((self.paths['TRAIN_SPLIT'], 'Input contents changed'),
                            (self.paths['BACKBONE'], 'Validation evidence source changed'),
                            (self.evidence, 'validation recipe changed'),
                            (self.root / job.RUNTIME_FILES[0], 'Runtime source changed')):
            original = path.read_bytes()
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, error):
                self.verify()
            path.write_bytes(original)
        changed = copy.deepcopy(self.report)
        changed['paths']['METADATA'] = str(self.root / 'different-audit')
        with self.assertRaisesRegex(ValueError, 'Input path changed'):
            self.verify(changed)
        changed = copy.deepcopy(self.report)
        changed['selected_recipe']['action_weight'] = 0.25
        with self.assertRaisesRegex(ValueError, 'validation recipe changed'):
            self.verify(changed)

    def test_failed_preparation_cannot_leave_stale_passing_report(self):
        experiment = self.root / 'experiment'
        path = experiment / 'preparation/preflight.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'preflight_passed': True}))
        with patch.object(job, 'EXPERIMENT', experiment), \
             patch.object(job, 'input_paths', return_value=self.paths), \
             patch('scripts.sta2_selected_test.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'preflight')):
            with self.assertRaises(subprocess.CalledProcessError):
                job.prepare()
        self.assertFalse(json.loads(path.read_text())['preflight_passed'])

    def test_preparation_requires_retained_logits_and_exact_recipe(self):
        experiment = self.root / 'experiment'
        def preflight(*args, **kwargs):
            environment = kwargs['env']
            self.assertEqual(environment['STA2_REQUIRE_ACTION_LOGITS'], '1')
            self.assertEqual(environment['STA2_ACTION_WEIGHT'], '0.5')
            self.assertNotIn('PREDICTIONS', environment)
            (experiment / 'preparation/preflight.json').write_text(json.dumps(self.report))
        with patch.object(job, 'EXPERIMENT', experiment), patch.object(job, 'ROOT', self.root), \
             patch.object(job, 'input_paths', return_value=self.paths), \
             patch.dict('os.environ', {'PREDICTIONS': '/unrelated/old-test.pt'}), \
             patch('scripts.sta2_selected_test.subprocess.run', side_effect=preflight):
            job.prepare()
        report = json.loads((experiment / 'preparation/preflight.json').read_text())
        self.assertEqual(report['runtime_source_sha256'], self.report['runtime_source_sha256'])

    def test_export_requires_complete_rich_test_reload_and_expected_fallbacks(self):
        valid = {'schema_version': 2, 'split': 'test', 'checkpoint_sha256': job.CHECKPOINT_SHA256,
            'fresh_reload_verified': True, 'action_retention': {'reload_verified': True},
            'test_events': 9668, 'prior_fallback_count': 28, 'event_counts_by_status': {'video_error': 0}}
        job.check_test_metrics(valid)
        for key, value in (('schema_version', 1), ('split', 'validation'), ('test_events', 7450),
                            ('fresh_reload_verified', False), ('prior_fallback_count', 29),
                            ('event_counts_by_status', {'video_error': 1}), ('action_retention', {})):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Inspect test coverage'):
                job.check_test_metrics({**valid, key: value})

    def test_export_rejects_changed_validation_snapshot_before_producing_submission(self):
        (self.root / 'preflight.json').write_text(json.dumps(self.report))
        (self.root / 'validation-selection.json').write_text('changed snapshot')
        with patch('scripts.export_sta2.export_submission') as exporter:
            with self.assertRaisesRegex(ValueError, 'Copied validation selection'):
                job.export(self.root)
            exporter.assert_not_called()


if __name__ == '__main__':
    unittest.main()
